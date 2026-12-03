# Data inventory (T0.05, 2026-11-24)

Produced by `python -m wp0.inventory` (counts in `data_inventory.json`). Loaders: `RealEEG/loaders.py`. Registry: `datasets.yaml`. All windows are counted, before rejection.

| Dataset | Subjects with data | Native rate | EEG channels | Recording per subject (median) | Design check | Outside the published design |
|---|---|---|---|---|---|---|
| GigaDB | 52 | 512 Hz | 64 | 1.1 min | 30–34 eyes-open windows | none (32–33) |
| LEMON | 212 (+3 unusable) | 2,500 Hz | 62 | 17.4 min | 8 eyes-closed + 8 eyes-open block starts | 3: 032309 (6.5 min, 3+3 blocks), 032382 (14 min, 6+5 blocks), 032366 (one duplicated EC marker; 480 windows as expected) |
| EEGMMIDB | 105 (+4 excluded a priori) | 160 Hz | 64 | 26.6 min | 30 + 30 baseline windows; 12 task runs × (15 T0 + 15 T1/T2) | 5: 014, 051, 069, 097, 109 (29 baseline windows, 59 s runs); 104 and 106 (shorter task runs, 170 and 169 events) |
| SSVEP | 35 | 250 Hz | 64 | 22 min | 40 targets × 6 blocks = 240 epochs | none |
| ds000117 | 16 | 1,100 Hz | 70 | 49.5 min | ~300 trials per condition (famous, unfamiliar, scrambled) | none (290–299) |
| Localize-MI | 7 subjects, 61 sessions (README) | — | 256 | — | not opened (P4 only) | — |

All deviations are properties of the distributed recordings, not loader errors. The selection rules (minimum good windows per state or class) already handle them.

Cosmetic loader finding: SSVEP `epoch_labels` print the `Freq_Phase.mat` phase in radians followed by "pi" (e.g. `1.57pi` means π/2). `stats.real` parses the number as radians. The label text is left unchanged because the derivatives would change.
