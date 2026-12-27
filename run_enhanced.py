#!/usr/bin/env python3
"""Runner wrapper for enhanced_pipeline.py (UTF-8 logging on Windows)."""
import sys, os, pathlib, io

ROOT = pathlib.Path(__file__).parent
LOG = ROOT / "enhanced_pipeline_log.txt"

# Force UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                               errors="replace", line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                               errors="replace", line_buffering=True)

class Tee:
    def __init__(self, *targets):
        self.targets = targets
    def write(self, msg):
        for t in self.targets:
            try: t.write(msg); t.flush()
            except: pass
    def flush(self):
        for t in self.targets:
            try: t.flush()
            except: pass

log_file = open(LOG, "w", encoding="utf-8")
sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)

print(f"[RUN] Logging to {LOG}")

# Run enhanced pipeline
code = (ROOT / "enhanced_pipeline.py").read_text(encoding="utf-8")
globs = {"__name__": "__main__", "__file__": str(ROOT / "enhanced_pipeline.py")}
exec(compile(code, str(ROOT / "enhanced_pipeline.py"), "exec"), globs)
log_file.close()
