import sys, io, json, requests, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from requests.auth import HTTPBasicAuth
auth = HTTPBasicAuth('brr115433', '675a1a36d1b8bf9faef0d30c86550cb4')
r = requests.get('https://www.kaggle.com/api/v1/kernels/output?userName=brr115433&kernelSlug=alzheimer-eeg-enhanced-pipeline-nsdi-biomarker', auth=auth)
data = r.json()
log_raw = data.get('logNullable','')
with open(r'c:\Users\brr33\Downloads\Alzymers\kaggle_output\raw_log.json', 'w', encoding='utf-8') as f:
    f.write(log_raw)
print(f"Log size: {len(log_raw)} chars")
entries_raw = re.findall(r'\{[^{}]+\}', log_raw)
print(f"Found {len(entries_raw)} log entries")
stdout_parts = []
for er in entries_raw:
    try:
        obj = json.loads(er)
        if obj.get('stream_name') == 'stdout':
            stdout_parts.append(obj['data'])
    except:
        pass
full_log = ''.join(stdout_parts)
print(f"Stdout length: {len(full_log)} chars")
print("=== LAST 6000 CHARS ===")
print(full_log[-6000:])
