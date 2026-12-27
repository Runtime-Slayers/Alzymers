"""Test OpenNeuro download URLs to find working format for .fdt files"""
import urllib.request
import json

test_urls = [
    # CRN API with snapshot
    "https://openneuro.org/crn/datasets/ds004504/snapshots/1.0.8/files/derivatives:eeg_preprocessing:sub-001:sub-001_task-eyesclosed_eeg.fdt",
    # CRN API without snapshot
    "https://openneuro.org/crn/datasets/ds004504/files/derivatives:eeg_preprocessing:sub-001:sub-001_task-eyesclosed_eeg.fdt",
    # S3 direct - standard path
    "https://s3.amazonaws.com/openneuro.org/ds004504/derivatives/eeg_preprocessing/sub-001/sub-001_task-eyesclosed_eeg.fdt",
    # S3 with version tag
    "https://s3.amazonaws.com/openneuro.org/ds004504/derivatives/eeg_preprocessing/sub-001/sub-001_task-eyesclosed_eeg.fdt?versionId=",
    # Raw data (not derivatives)
    "https://openneuro.org/crn/datasets/ds004504/snapshots/1.0.8/files/sub-001:eeg:sub-001_task-eyesclosed_eeg.set",
    "https://openneuro.org/crn/datasets/ds004504/snapshots/1.0.8/files/sub-001:eeg:sub-001_task-eyesclosed_eeg.fdt",
    # Try without eeg subfolder
    "https://openneuro.org/crn/datasets/ds004504/snapshots/1.0.8/files/sub-001:sub-001_task-eyesclosed_eeg.fdt",
]

for i, url in enumerate(test_urls):
    print(f"\n--- Test {i+1} ---")
    print(f"URL: {url[:100]}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=30)
        content_len = resp.headers.get("Content-Length", "unknown")
        content_type = resp.headers.get("Content-Type", "unknown")
        data = resp.read(200)
        resp.close()
        
        print(f"  STATUS: {resp.status}")
        print(f"  Content-Length: {content_len}")
        print(f"  Content-Type: {content_type}")
        print(f"  First 50 bytes: {data[:50]}")
        
        # Check if it's actual binary data (not HTML/JSON error)
        if len(data) > 100 and not data[:10].startswith(b"<!") and not data[:10].startswith(b"{"):
            print("  >>> LOOKS LIKE REAL DATA! <<<")
        elif data[:10].startswith(b"{"):
            try:
                full = data.decode("utf-8", errors="replace")
                print(f"  JSON response: {full[:200]}")
            except:
                pass
    except urllib.error.HTTPError as e:
        print(f"  HTTP ERROR: {e.code} {e.reason}")
        body = e.read(200).decode("utf-8", errors="replace")
        print(f"  Body: {body[:200]}")
    except Exception as e:
        print(f"  ERROR: {type(e).__name__}: {e}")
