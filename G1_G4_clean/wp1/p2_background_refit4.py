"""P2 next-step 16 prerequisite, background refit round 4 (owner 2026-12-02: "Refit exponent first"). CALIBRATION
ONLY; not a look. Same rules and code as round 3 (wp1.p2_background_refit3; rules 1 and 3-6 unchanged), new
candidate grid (rule 2), declared before any round-4 run.

Round 3 outcome (reports/wp1/p2_background_refit3.json, 5 of 9 screened, none feasible): the exponent responds
about 1.05 x d (d = 0.05 -> 1.166-1.178; alpha height adds ~0.004 per 1.5 dB), and the binding check is
gigadb/aperiodic_exponent against the #13 reference (GigaDB there at 0.03 S, so +0.11 S already at d = 0.05);
against look 4 the binding check is alpha_peak_db (LEMON, EEGMMIDB), relieved by a higher alpha height
(H = 19: +0.05 S). Window from those numbers: LEMON needs the exponent >= ~1.134 (look 4, margin 0.03), GigaDB
<= ~1.14 (#13, margin 0.03), i.e. d about 0.01-0.03 with H about 19-22.

Rule 2 (round 4): temporal_alpha = [0.35, 1.65] + d, d in SHIFTS = (0.01, 0.02, 0.03), crossed with
alpha_peak.height_db = [0, H], H in HEIGHTS = (19, 20.5, 22) (probability 0.7 unchanged). Rules 3-6 as round 3:
N_SCREEN 300 per family; feasible if every change against pinned look 4 and against the #13 reference is
<= 0.1 - 0.03 S; smallest worst change against look 4 wins (ties within 0.02 to the smallest move); confirmation
N_CONFIRM 1000 per family by wp1.p2_gcompose_merge; applied only if the merge gate passes and every change against
look 4 is <= 0.1 S; event fits re-checked after applying.

    python -m wp1.p2_background_refit4 [--jobs 20]
"""
from __future__ import annotations

from pathlib import Path

from wp1 import p2_background_refit3 as R

CODE_ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    R.__doc__ = __doc__ + '\n--- round 3 rules (unchanged except rule 2) ---\n' + R.__doc__
    R.OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_background_refit4.json'
    R.SHIFTS = (0.01, 0.02, 0.03)
    R.HEIGHTS = (19.0, 20.5, 22.0)
    R.TAG = 'p2_refit4'
    R.CONFIRM_NAME = 'p2_refit4_confirm'
    R.MERGE_OUT = 'p2_gcompose_merge_refit4.json'
    R.main(argv)


if __name__ == '__main__':
    main()
