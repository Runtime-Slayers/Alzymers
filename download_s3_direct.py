"""
Download all 88 subjects' preprocessed EEG .set files from OpenNeuro ds004504 via S3.
The data is stored as EEGLAB .set files with embedded data (no separate .fdt files).

S3 bucket: openneuro.org
File prefix: ds004504/
URL pattern: https://s3.amazonaws.com/openneuro.org/ds004504/derivatives/sub-XXX/eeg/sub-XXX_task-eyesclosed_eeg.set
"""
import urllib.request
import os
import sys
import time
import json

BASE_S3_URL = "https://s3.amazonaws.com/openneuro.org/ds004504"
DERIVATIVES_PATH = "derivatives/{sub}/eeg/{sub}_task-eyesclosed_eeg.set"
OUTPUT_DIR = os.path.join("data", "ds004504_real", "derivatives")
PARTICIPANTS_FILE = os.path.join("data", "ds004504_real", "participants.tsv")

# Also download participants.tsv if not present
PARTICIPANTS_S3 = f"{BASE_S3_URL}/participants.tsv"

def download_file(url, dest_path, retries=3):
    """Download a file with retry logic"""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Python EEG Research)"})
            resp = urllib.request.urlopen(req, timeout=120)
            
            total_size = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            
            with open(dest_path, "wb") as f:
                while True:
                    chunk = resp.read(65536)  # 64KB chunks
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
            
            actual_size = os.path.getsize(dest_path)
            if total_size > 0 and actual_size != total_size:
                print(f"    Size mismatch: expected {total_size}, got {actual_size}")
                if attempt < retries - 1:
                    os.remove(dest_path)
                    continue
            
            return actual_size
            
        except Exception as e:
            if attempt < retries - 1:
                print(f"    Retry {attempt+1}: {e}")
                time.sleep(2 ** attempt)
            else:
                print(f"    FAILED after {retries} attempts: {e}")
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                return 0
    return 0


def main():
    print("=" * 70)
    print("OpenNeuro ds004504 - S3 Direct Download (Preprocessed EEG)")
    print("=" * 70)
    
    # Download participants.tsv first
    participants_dest = os.path.join("data", "ds004504_real", "participants.tsv")
    if not os.path.exists(participants_dest) or os.path.getsize(participants_dest) < 100:
        print("\n[0] Downloading participants.tsv...")
        size = download_file(PARTICIPANTS_S3, participants_dest)
        print(f"    Got {size} bytes")
    
    # Parse participants to get labels
    labels = {}
    if os.path.exists(participants_dest):
        with open(participants_dest, "r") as f:
            lines = f.readlines()
            header = lines[0].strip().split("\t")
            group_idx = header.index("Group") if "Group" in header else -1
            for line in lines[1:]:
                parts = line.strip().split("\t")
                if len(parts) > 0:
                    sub_id = parts[0]
                    group = parts[group_idx] if group_idx >= 0 and group_idx < len(parts) else "unknown"
                    labels[sub_id] = group
    
    print(f"\nParticipant labels: {len(labels)}")
    for g in set(labels.values()):
        count = sum(1 for v in labels.values() if v == g)
        print(f"  {g}: {count}")
    
    # Download all 88 subjects
    print(f"\n[1] Downloading preprocessed .set files...")
    total_downloaded = 0
    total_skipped = 0
    total_failed = 0
    total_bytes = 0
    failed_subjects = []
    
    for i in range(1, 89):
        sub_id = f"sub-{i:03d}"
        rel_path = DERIVATIVES_PATH.format(sub=sub_id)
        url = f"{BASE_S3_URL}/{rel_path}"
        
        # Save in a flat structure for easier access
        dest = os.path.join(OUTPUT_DIR, sub_id, f"{sub_id}_task-eyesclosed_eeg.set")
        
        # Check if already downloaded
        if os.path.exists(dest) and os.path.getsize(dest) > 100000:  # > 100KB means real data
            total_skipped += 1
            total_bytes += os.path.getsize(dest)
            continue
        
        group = labels.get(sub_id, "?")
        sys.stdout.write(f"\r  [{i:2d}/88] {sub_id} ({group})... ")
        sys.stdout.flush()
        
        size = download_file(url, dest)
        
        if size > 0:
            total_downloaded += 1
            total_bytes += size
            sys.stdout.write(f"{size/1024/1024:.1f} MB OK\n")
        else:
            total_failed += 1
            failed_subjects.append(sub_id)
            sys.stdout.write("FAILED\n")
        
        # Don't hammer the server
        time.sleep(0.3)
    
    print(f"\n{'=' * 70}")
    print(f"Download Summary:")
    print(f"  Downloaded: {total_downloaded}")
    print(f"  Skipped (already had): {total_skipped}")
    print(f"  Failed: {total_failed}")
    print(f"  Total data: {total_bytes / 1024 / 1024:.1f} MB")
    if failed_subjects:
        print(f"  Failed subjects: {failed_subjects}")
    
    # Validate with MNE
    print(f"\n[2] Validating with MNE...")
    import mne
    readable_count = 0
    failed_read = []
    
    for i in range(1, 89):
        sub_id = f"sub-{i:03d}"
        set_file = os.path.join(OUTPUT_DIR, sub_id, f"{sub_id}_task-eyesclosed_eeg.set")
        
        if not os.path.exists(set_file):
            failed_read.append(sub_id)
            continue
        
        try:
            raw = mne.io.read_raw_eeglab(set_file, preload=False, verbose=False)
            n_ch = len(raw.ch_names)
            duration = raw.n_times / raw.info["sfreq"]
            readable_count += 1
            if i <= 5 or i % 20 == 0:
                print(f"  {sub_id}: {n_ch} channels, {duration:.1f}s, {raw.info['sfreq']} Hz")
        except Exception as e:
            failed_read.append(sub_id)
            if len(failed_read) <= 5:
                print(f"  {sub_id}: FAILED - {e}")
    
    print(f"\n{'=' * 70}")
    print(f"Validation Summary:")
    print(f"  Readable by MNE: {readable_count}/88")
    print(f"  Failed: {len(failed_read)}")
    if failed_read:
        print(f"  Failed subjects: {failed_read[:10]}...")
    
    # Save metadata
    metadata = {
        "dataset": "OpenNeuro ds004504",
        "version": "1.0.8",
        "source": "S3 direct download (preprocessed derivatives)",
        "total_subjects": 88,
        "readable": readable_count,
        "download_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "labels": labels
    }
    meta_path = os.path.join("data", "ds004504_real", "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved to {meta_path}")


if __name__ == "__main__":
    main()
