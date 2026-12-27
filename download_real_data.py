"""
download_real_data.py
=====================
Download the real OpenNeuro ds004504 dataset with retries.
Specifically targets the derivatives (preprocessed) EEG files.
"""
import asyncio
import pathlib
import sys
import os

DATA_DIR = pathlib.Path(r"C:\Users\brr33\Downloads\Alzymers\data\ds004504_real")

async def download_with_retry(max_attempts=3):
    """Try downloading with openneuro-py, retrying on timeout."""
    from openneuro import download
    
    for attempt in range(1, max_attempts + 1):
        print(f"\n{'='*60}")
        print(f"  Download attempt {attempt}/{max_attempts}")
        print(f"{'='*60}")
        try:
            download(
                dataset="ds004504",
                target_dir=str(DATA_DIR),
                include=["derivatives", "participants.tsv", "participants.json"],
            )
            print("\n[SUCCESS] Download completed!")
            return True
        except Exception as e:
            print(f"\n[WARN] Attempt {attempt} failed: {e}")
            if attempt < max_attempts:
                print("  Retrying in 5 seconds...")
                await asyncio.sleep(5)
    
    return False

def check_status():
    """Check what we have after download."""
    deriv = DATA_DIR / "derivatives"
    if not deriv.exists():
        print("[ERROR] No derivatives folder found")
        return
    
    sets = list(deriv.rglob("*.set"))
    fdts = list(deriv.rglob("*.fdt"))
    print(f"\n[STATUS] .set files: {len(sets)}, .fdt files: {len(fdts)}")
    
    # Check readability
    import mne
    ok, fail = 0, 0
    for f in sorted(sets):
        sz = f.stat().st_size
        if sz < 1000:
            continue
        try:
            raw = mne.io.read_raw_eeglab(str(f), preload=True, verbose=False)
            ok += 1
        except:
            fail += 1
    
    print(f"[STATUS] Readable: {ok}, Failed: {fail}")
    return ok

def main():
    # Run the async download
    success = asyncio.run(download_with_retry(max_attempts=3))
    
    # Check what we got
    readable = check_status()
    
    if readable and readable >= 30:
        print(f"\n[OK] {readable} subjects readable — enough for the pipeline!")
    elif readable and readable >= 10:
        print(f"\n[OK] {readable} subjects readable — limited but usable")
    else:
        print(f"\n[WARN] Only {readable} subjects readable")
        print("  Will supplement with targeted per-subject downloads...")
        download_individual_subjects()

def download_individual_subjects():
    """Download subjects one at a time from S3 as fallback."""
    import requests
    
    deriv = DATA_DIR / "derivatives"
    base_url = "https://s3.amazonaws.com/openneuro.org/ds004504"
    
    # Try multiple version tags
    versions = ["1.0.8", "1.0.7", "1.0.6"]
    
    for i in range(1, 89):
        sub = f"sub-{i:03d}"
        sub_dir = deriv / sub / "eeg"
        set_file = sub_dir / f"{sub}_task-eyesclosed_eeg.set"
        fdt_file = sub_dir / f"{sub}_task-eyesclosed_eeg.fdt"
        
        # Skip if already readable
        if set_file.exists():
            try:
                import mne
                raw = mne.io.read_raw_eeglab(str(set_file), preload=True, verbose=False)
                continue  # Already works
            except:
                pass
        
        # Try downloading from S3
        sub_dir.mkdir(parents=True, exist_ok=True)
        for ver in versions:
            for fname in [f"{sub}_task-eyesclosed_eeg.set", f"{sub}_task-eyesclosed_eeg.fdt"]:
                url = f"{base_url}/{ver}/derivatives/{sub}/eeg/{fname}"
                dest = sub_dir / fname
                if dest.exists() and dest.stat().st_size > 50000:
                    continue
                try:
                    print(f"  Downloading {sub}/{fname} (v{ver})...")
                    r = requests.get(url, timeout=120, stream=True)
                    if r.status_code == 200:
                        with open(dest, 'wb') as f:
                            for chunk in r.iter_content(8192):
                                f.write(chunk)
                        print(f"    OK ({dest.stat().st_size} bytes)")
                    else:
                        pass  # Try next version
                except Exception as e:
                    print(f"    Failed: {e}")

if __name__ == "__main__":
    main()
