"""
Download OpenNeuro ds004504 EEG data using the GraphQL API to get proper S3 URLs.
This is the correct way to download files that are stored via git-annex.
"""
import urllib.request
import json
import os
import time
import sys

DATASET = "ds004504"
VERSION = "1.0.8"
BASE_DIR = os.path.join("data", "ds004504_real", "derivatives", "eeg_preprocessing")
GRAPHQL_URL = "https://openneuro.org/crn/graphql"

def graphql_query(query, variables=None):
    """Execute a GraphQL query against OpenNeuro"""
    payload = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Python EEG Research)"
        }
    )
    try:
        resp = urllib.request.urlopen(req, timeout=60)
        return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"GraphQL error: {e}")
        return None

def get_snapshot_files(dataset, tag, path_prefix=""):
    """Get file listing with download URLs from a dataset snapshot"""
    query = """
    query snapshotFiles($datasetId: ID!, $tag: String!, $tree: String) {
        snapshot(datasetId: $datasetId, tag: $tag) {
            files(tree: $tree) {
                id
                filename
                size
                urls
                directory
            }
        }
    }
    """
    variables = {
        "datasetId": dataset,
        "tag": tag,
        "tree": path_prefix if path_prefix else None
    }
    return graphql_query(query, variables)

def get_file_download_url(dataset, tag, filepath):
    """Get download URL for a specific file"""
    # Try the file-specific query
    query = """
    query snapshotFile($datasetId: ID!, $tag: String!, $filename: String!) {
        snapshot(datasetId: $datasetId, tag: $tag) {
            files(tree: $filename) {
                id
                filename
                size
                urls
            }
        }
    }
    """
    variables = {
        "datasetId": dataset,
        "tag": tag,
        "filename": filepath
    }
    return graphql_query(query, variables)

def download_file(url, dest_path, expected_size=None):
    """Download a file from URL to destination path"""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    # Skip if already downloaded with correct size
    if os.path.exists(dest_path):
        existing_size = os.path.getsize(dest_path)
        if expected_size and existing_size == expected_size:
            return True
        elif existing_size > 1000:  # Seems like real data
            return True
    
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=120)
        
        with open(dest_path, "wb") as f:
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                f.write(chunk)
        
        file_size = os.path.getsize(dest_path)
        if file_size < 100:  # Too small, likely an error page
            os.remove(dest_path)
            return False
        return True
    except Exception as e:
        print(f"    Download error: {e}")
        if os.path.exists(dest_path) and os.path.getsize(dest_path) < 100:
            os.remove(dest_path)
        return False

def main():
    print("=" * 70)
    print("OpenNeuro ds004504 - GraphQL API Download")
    print("=" * 70)
    
    # Step 1: Query the dataset structure
    print("\n[1] Querying dataset file structure via GraphQL...")
    
    # First, list the top-level of derivatives/eeg_preprocessing
    result = get_snapshot_files(DATASET, VERSION, "derivatives:eeg_preprocessing")
    
    if not result:
        print("Failed to query GraphQL. Trying alternative approach...")
        # Try listing top-level first
        result = get_snapshot_files(DATASET, VERSION)
        if result:
            print("Top-level files:")
            snapshot = result.get("data", {}).get("snapshot", {})
            files = snapshot.get("files", [])
            for f in files[:20]:
                print(f"  {f['filename']} (dir={f.get('directory')}, size={f.get('size')})")
        return
    
    snapshot_data = result.get("data", {}).get("snapshot", {})
    files = snapshot_data.get("files", [])
    
    if not files:
        print("No files found in derivatives/eeg_preprocessing")
        print(f"Raw response: {json.dumps(result, indent=2)[:500]}")
        
        # Try listing derivatives
        print("\nTrying to list derivatives...")
        result2 = get_snapshot_files(DATASET, VERSION, "derivatives")
        if result2:
            files2 = result2.get("data", {}).get("snapshot", {}).get("files", [])
            for f in files2[:20]:
                print(f"  {f['filename']} (dir={f.get('directory')}, size={f.get('size')})")
        return
    
    print(f"Found {len(files)} items in derivatives/eeg_preprocessing")
    
    # Step 2: Get subject directories
    subject_dirs = [f for f in files if f.get("directory")]
    regular_files = [f for f in files if not f.get("directory")]
    
    print(f"  Subject directories: {len(subject_dirs)}")
    print(f"  Regular files: {len(regular_files)}")
    
    if subject_dirs:
        print(f"  First few: {[d['filename'] for d in subject_dirs[:5]]}")
    
    # Step 3: For each subject, get the .fdt and .set files
    total_downloaded = 0
    total_failed = 0
    
    subjects = sorted(subject_dirs, key=lambda x: x["filename"])
    
    for i, subj in enumerate(subjects):
        subj_name = subj["filename"]
        print(f"\n[{i+1}/{len(subjects)}] Processing {subj_name}...")
        
        # Query files in this subject directory
        tree_path = f"derivatives:eeg_preprocessing:{subj_name}"
        sub_result = get_snapshot_files(DATASET, VERSION, tree_path)
        
        if not sub_result:
            print(f"  Failed to query {subj_name}")
            total_failed += 1
            continue
        
        sub_files = sub_result.get("data", {}).get("snapshot", {}).get("files", [])
        
        if not sub_files:
            print(f"  No files found for {subj_name}")
            total_failed += 1
            continue
        
        for sf in sub_files:
            fname = sf["filename"]
            fsize = sf.get("size", 0)
            furls = sf.get("urls", [])
            
            if not fname.endswith((".set", ".fdt")):
                continue
            
            dest = os.path.join(BASE_DIR, subj_name, fname)
            
            # Check if already downloaded
            if os.path.exists(dest) and os.path.getsize(dest) > 1000:
                if not fname.endswith(".fdt"):
                    continue
                # For .fdt, check size matches
                if fsize and os.path.getsize(dest) >= fsize * 0.9:
                    print(f"  Already have {fname} ({os.path.getsize(dest)} bytes)")
                    continue
            
            print(f"  Downloading {fname} ({fsize} bytes, {len(furls)} URLs)...")
            
            if furls:
                # Try each URL
                downloaded = False
                for url in furls:
                    if download_file(url, dest, fsize):
                        actual_size = os.path.getsize(dest)
                        print(f"    OK: {actual_size} bytes")
                        total_downloaded += 1
                        downloaded = True
                        break
                    else:
                        print(f"    Failed URL: {url[:80]}...")
                
                if not downloaded:
                    print(f"    FAILED all URLs for {fname}")
                    total_failed += 1
            else:
                print(f"    No download URLs available for {fname}")
                total_failed += 1
        
        # Small delay between subjects
        time.sleep(0.5)
    
    # Step 4: Summary
    print("\n" + "=" * 70)
    print(f"Download complete: {total_downloaded} files downloaded, {total_failed} failed")
    
    # Count .fdt files
    fdt_count = 0
    set_count = 0
    for root, dirs, files_list in os.walk(BASE_DIR):
        for f in files_list:
            if f.endswith(".fdt"):
                fdt_count += 1
            elif f.endswith(".set"):
                set_count += 1
    
    print(f"Total .set files: {set_count}")
    print(f"Total .fdt files: {fdt_count}")
    
    # Test readability
    print("\n[5] Testing MNE readability...")
    import mne
    readable = 0
    failed = 0
    for subj_dir in sorted(os.listdir(BASE_DIR)):
        subj_path = os.path.join(BASE_DIR, subj_dir)
        if not os.path.isdir(subj_path):
            continue
        set_files = [f for f in os.listdir(subj_path) if f.endswith(".set")]
        for sf in set_files:
            try:
                raw = mne.io.read_raw_eeglab(os.path.join(subj_path, sf), preload=True, verbose=False)
                readable += 1
            except:
                failed += 1
    
    print(f"Readable: {readable}, Failed: {failed}")

if __name__ == "__main__":
    main()
