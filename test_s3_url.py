"""
Test S3 download URL for OpenNeuro ds004504 using exporttree paths.
Based on git-annex config: bucket=openneuro.org, fileprefix=ds004504/
"""
import urllib.request
import os

# Try different URL patterns
test_urls = [
    "https://s3.amazonaws.com/openneuro.org/ds004504/derivatives/sub-001/eeg/sub-001_task-eyesclosed_eeg.set",
    "https://openneuro.org.s3.amazonaws.com/ds004504/derivatives/sub-001/eeg/sub-001_task-eyesclosed_eeg.set",
    # Also try raw data (not derivatives)
    "https://s3.amazonaws.com/openneuro.org/ds004504/sub-001/eeg/sub-001_task-eyesclosed_eeg.set",
    "https://s3.amazonaws.com/openneuro.org/ds004504/sub-001/eeg/sub-001_task-eyesclosed_eeg.fdt",
]

for url in test_urls:
    print(f"\nTrying: {url}")
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=30)
        print(f"  STATUS: {resp.status}")
        print(f"  Content-Length: {resp.headers.get('Content-Length', 'unknown')}")
        print(f"  Content-Type: {resp.headers.get('Content-Type', 'unknown')}")
        print(f"  x-amz-version-id: {resp.headers.get('x-amz-version-id', 'N/A')}")
        print("  >>> SUCCESS <<<")
    except urllib.error.HTTPError as e:
        print(f"  HTTP ERROR: {e.code} {e.reason}")
        # Check for version-id based access
        if e.code == 404:
            # Maybe we need a version ID. Let me check the response headers
            print(f"  Headers: {dict(e.headers)}")
    except Exception as e:
        print(f"  ERROR: {type(e).__name__}: {e}")
