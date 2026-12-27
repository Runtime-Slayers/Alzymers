"""Quick test: can MNE read the real .set files?"""
import pathlib, mne

p = pathlib.Path(r"C:\Users\brr33\Downloads\Alzymers\data\ds004504_real\derivatives")
ok, fail, small = 0, 0, 0
for f in sorted(p.rglob("*.set")):
    sz = f.stat().st_size
    if sz < 50_000:          # some files are tiny / incomplete
        small += 1
        continue
    try:
        raw = mne.io.read_raw_eeglab(str(f), preload=True, verbose=False)
        nchan = raw.info["nchan"]
        sfreq = raw.info["sfreq"]
        dur = raw.n_times / sfreq
        if ok < 5:
            print(f"  OK  {f.parent.parent.name}: {nchan} ch, {sfreq} Hz, {dur:.1f}s")
        ok += 1
    except Exception as e:
        if fail < 5:
            print(f"  FAIL {f.parent.parent.name}: {e}")
        fail += 1

print(f"\nTotal: {ok} readable, {fail} failed, {small} too-small (skipped)")
