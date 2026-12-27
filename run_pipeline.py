"""Run the pipeline and capture ALL output to a log file."""
import sys, os, io

os.chdir(r'C:\Users\brr33\Downloads\Alzymers')
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Redirect stdout/stderr to file with line buffering
log = open('pipeline_full_log.txt', 'w', encoding='utf-8', buffering=1)
sys.stdout = log
sys.stderr = log

try:
    code = open('alzheimer_eeg_pipeline.py', encoding='utf-8').read()
    exec(compile(code, 'alzheimer_eeg_pipeline.py', 'exec'), {
        '__name__': '__main__',
        '__file__': os.path.abspath('alzheimer_eeg_pipeline.py'),
    })
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"\n\nFATAL ERROR: {e}")
finally:
    log.flush()
    log.close()
