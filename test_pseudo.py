import numpy as np

# Setup pseudo data
sids_all = np.array(['c', 'b', 'b', 'a', 'c', 'a', 'b', 'c'])
y_all = np.array([2, 1, 1, 0, 2, 0, 1, 2])

unique_sids = np.unique(sids_all)
y_subj = np.zeros(len(unique_sids), dtype=int)

for i, sid in enumerate(unique_sids):
    mask = sids_all == sid
    y_subj[i] = y_all[mask][0]

print("unique_sids:", unique_sids)
print("y_subj:", y_subj)
