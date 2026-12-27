"""
Fast parallel download of all 88 subjects from S3.
Uses ThreadPoolExecutor for concurrent downloads.
"""
import urllib.request
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_S3_URL = "https://s3.amazonaws.com/openneuro.org/ds004504"
OUTPUT_DIR = os.path.join("data", "ds004504_real", "derivatives")

def dl_one(sub_id):
    """Download one subject. Returns (sub_id, size) or (sub_id, 0) on failure."""
    url = f"{BASE_S3_URL}/derivatives/{sub_id}/eeg/{sub_id}_task-eyesclosed_eeg.set"
    dest = os.path.join(OUTPUT_DIR, sub_id, f"{sub_id}_task-eyesclosed_eeg.set")
    
    # Skip if already downloaded
    if os.path.exists(dest) and os.path.getsize(dest) > 100000:
        return (sub_id, os.path.getsize(dest), "skip")
    
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            resp = urllib.request.urlopen(req, timeout=180)
            with open(dest, "wb") as f:
                while True:
                    chunk = resp.read(131072)  # 128KB chunks
                    if not chunk:
                        break
                    f.write(chunk)
            size = os.path.getsize(dest)
            if size > 100000:
                return (sub_id, size, "ok")
            else:
                os.remove(dest)
        except Exception as e:
            if os.path.exists(dest):
                try: os.remove(dest)
                except: pass
            if attempt < 2:
                time.sleep(3)
    return (sub_id, 0, "fail")


def main():
    print(f"Downloading 88 subjects from S3...", flush=True)
    
    subjects = [f"sub-{i:03d}" for i in range(1, 89)]
    
    ok = 0
    skip = 0
    fail = 0
    failed = []
    total_bytes = 0
    
    t0 = time.time()
    
    # Use 4 concurrent downloads
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(dl_one, s): s for s in subjects}
        for future in as_completed(futures):
            sub_id, size, status = future.result()
            total_bytes += size
            if status == "ok":
                ok += 1
                print(f"  {sub_id}: {size/1024/1024:.1f} MB", flush=True)
            elif status == "skip":
                skip += 1
            else:
                fail += 1
                failed.append(sub_id)
                print(f"  {sub_id}: FAILED", flush=True)
    
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s", flush=True)
    print(f"  New: {ok}, Skipped: {skip}, Failed: {fail}", flush=True)
    print(f"  Total: {total_bytes/1024/1024:.0f} MB", flush=True)
    if failed:
        print(f"  Failed: {sorted(failed)}", flush=True)
    
    # Quick validation
    print(f"\nValidating with MNE...", flush=True)
    import mne
    readable = 0
    for i in range(1, 89):
        sub = f"sub-{i:03d}"
        f = os.path.join(OUTPUT_DIR, sub, f"{sub}_task-eyesclosed_eeg.set")
        if os.path.exists(f) and os.path.getsize(f) > 100000:
            try:
                raw = mne.io.read_raw_eeglab(f, preload=False, verbose=False)
                readable += 1
            except:
                pass
    print(f"MNE readable: {readable}/88", flush=True)


if __name__ == "__main__":
    main()
