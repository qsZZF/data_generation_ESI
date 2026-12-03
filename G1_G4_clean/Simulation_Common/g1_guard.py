"""T1.11 guard: integrity-checked cache for G1's residual operator (Simulation_G1.multiscale), G1 content hashes and
the blocking incident record.

Why. In P1 validation look 1 (2026-11-24, 20 workers) ten G1 draws failed with "Residual draw has zero/nonfinite
energy after coarse-mode projection". The failures were per worker and persistent: in every affected chunk every
residual-using recipe failed and every recipe without the residual step passed, and at least 6 of the 20 workers went
bad within the last ~13 s of the G1 phase. All 684 residual-using recipes share ONE operator key, so each worker
builds the operator (SuperLU factor of M + l^2 K, projection basis q, root mass) once and reuses it for every later
draw: it is the only per-worker object on that path that persists. The failure was not reproduced by sequential
replay (1000 draws, one process), worker-history emulation, heap poisoning, or a 20-worker rerun of the same job
order (reports/wp1/t111_g1_defect.md).

Containment (owner, 2026-11-29; the root cause stays open and T1.11 still blocks P3):
  * the guard is always on: every G1 simulator used for data goes through `install`, and consumers check it with
    `assert_guarded`; there is no switch to turn it off;
  * the cache holds a PRIVATE copy of each operator whose arrays (q, root mass) are read-only, so no later write
    through any reference can change it; the SuperLU factor cannot be copied and is checked by the probe solve;
  * every operator is fingerprinted when first built (SHA-256 of q and root mass, a fixed probe solve through the
    factor). That first fingerprint is the reference for the life of the process: every reuse, every re-insert and
    every rebuild of the same key must match it;
  * every stored G1 component carries `content_hash` (SHA-256 of its float64 array), and a random 1 % of the G1
    draws of a dataset (all of them for its first batch) are replayed in NEW processes and must match bitwise
    (wp1/t111_recheck.py);
  * any incident blocks: it raises in the drawing process and writes a record; `check_clear` refuses while any
    record exists (store finalize, recheck, gates). Records are removed only by the owner.

Thread pin (owner, 2026-11-30, part of the acceptance before the first production batch). BLAS rounding depends on
the thread count (T1.10), so a recheck at another count would report bitwise mismatches that are not defects. Every
G1 draw of a guarded simulator therefore runs at BLAS_THREADS (one) BLAS/OpenMP thread whatever the caller set
(`pinned`), and a draw whose pin does not take effect is refused (G1ThreadPinError: an environment error, not an
incident). Store parts record the pin and the BLAS library identity (`blas_environment`); the recheck replays at the
recorded count and refuses, without an incident, an environment that differs.

G1's `generate_residual_patterns` accepts any MutableMapping as its cache, and the simulator only creates a plain
dict when `_multiscale_operator_cache` is absent. The pin is a subclass of G1SourceSimulator defined here. So no G1
file changes (frozen-recipe identity is kept), and outputs are bitwise identical to unguarded single-thread draws.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path

import numpy as np

INCIDENT_DIR = Path(os.environ.get('ESI_G1_INCIDENT_DIR', Path(__file__).resolve().parents[1] / 'reports' / 'wp1' /
                                   't111_incidents'))
PROBE_SEED = 20261125
READ_ONLY = ('q', 'root_mass')
BLAS_THREADS = 1                                   # every G1 draw, in generation, store replay and recheck
BLAS_IDENTITY = ('user_api', 'internal_api', 'version', 'architecture', 'threading_layer', 'library')


class G1OperatorCacheCorrupted(RuntimeError):
    """A cached G1 residual operator changed after it was built."""


class G1IncidentBlocking(RuntimeError):
    """A G1 incident record exists; data that depends on G1 replay may not be accepted until the owner clears it."""


class G1ThreadPinError(RuntimeError):
    """A G1 draw could not run at the pinned thread count, or a recheck environment differs from the recorded one.
    An environment error, not a defect: no incident is written, the draw or the recheck is refused."""


# ------------------------------------------------------------------------------------------------ thread pin
def thread_state():
    """Thread pools loaded in this process (threadpoolctl), with the BLAS library identity and current thread count."""
    from threadpoolctl import threadpool_info
    return [dict(user_api=i.get('user_api'), internal_api=i.get('internal_api'), version=i.get('version'),
                 architecture=i.get('architecture'), threading_layer=i.get('threading_layer'),
                 library=Path(i.get('filepath') or '').name, num_threads=i.get('num_threads'))
            for i in threadpool_info()]


def _g1_pools():
    """The BLAS pools G1 computes with: numpy's and scipy's. Other libraries (torch, sklearn's OpenMP) may load more
    pools in some processes; they are limited by `pinned` but are not part of the recorded identity."""
    import numpy
    import scipy
    import scipy.linalg                             # noqa: F401  (loads scipy's BLAS)
    from threadpoolctl import threadpool_info
    homes = [Path(m.__file__).resolve().parent for m in (numpy, scipy)]
    homes += [h.parent / f'{h.name}.libs' for h in homes]         # wheel-vendored libraries sit beside the package
    own = [i for i in threadpool_info() if i.get('user_api') == 'blas'
           and any(h in Path(i.get('filepath') or '').resolve().parents for h in homes)]
    return own or [i for i in threadpool_info() if i.get('user_api') == 'blas']


def blas_environment():
    """What a store part records: the pinned count and the identity of numpy's and scipy's BLAS (sorted, no counts)."""
    pools = sorted({(i.get('user_api'), i.get('internal_api'), i.get('version'), i.get('architecture'),
                     i.get('threading_layer'), Path(i.get('filepath') or '').name) for i in _g1_pools()}, key=str)
    return dict(blas_threads=BLAS_THREADS, pools=[dict(zip(BLAS_IDENTITY, p)) for p in pools])


def environment_differences(recorded, now=None):
    """[] if `recorded` (a part's blas_environment) matches this process; otherwise what differs."""
    now = now or blas_environment()
    if not recorded:
        return ['the part records no G1 thread pin (written before 2026-11-30)']
    out = []
    if recorded.get('blas_threads') != now['blas_threads']:
        out.append(f"blas_threads: recorded {recorded.get('blas_threads')}, this process pins {now['blas_threads']}")
    key = lambda p: tuple(str(p.get(k)) for k in BLAS_IDENTITY)
    rec, cur = {key(p) for p in recorded.get('pools', [])}, {key(p) for p in now['pools']}
    if rec != cur:
        out.append(f'BLAS pools: recorded {sorted(rec - cur)}, here {sorted(cur - rec)}')
    return out


@contextlib.contextmanager
def pinned():
    """Run the body at BLAS_THREADS for every BLAS/OpenMP pool; refuse if the limit does not take effect."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=BLAS_THREADS):
        off = [s for s in thread_state() if s['num_threads'] != BLAS_THREADS]
        if off:
            raise G1ThreadPinError(f'G1 draw not at {BLAS_THREADS} thread(s): '
                                   + ', '.join(f"{s['library']}={s['num_threads']}" for s in off))
        yield


_GUARDED = None


def _guarded_class():
    """GuardedG1SourceSimulator: G1SourceSimulator whose public draws run pinned. Defined on first use so importing
    this module does not import G1; reachable as `g1_guard.GuardedG1SourceSimulator` (module __getattr__) so a
    guarded simulator still pickles."""
    global _GUARDED
    if _GUARDED is None:
        from Simulation_G1.g1_simulation_core import G1SourceSimulator

        class GuardedG1SourceSimulator(G1SourceSimulator):
            def generate_source(self, *args, **kwargs):
                with pinned():
                    return super().generate_source(*args, **kwargs)

            def generate_sample(self, *args, **kwargs):
                with pinned():
                    return super().generate_sample(*args, **kwargs)

            def generate_sensor(self, *args, **kwargs):
                with pinned():
                    return super().generate_sensor(*args, **kwargs)

        GuardedG1SourceSimulator.__module__ = __name__
        GuardedG1SourceSimulator.__qualname__ = 'GuardedG1SourceSimulator'
        _GUARDED = GuardedG1SourceSimulator
    return _GUARDED


def __getattr__(name):
    if name == 'GuardedG1SourceSimulator':
        return _guarded_class()
    raise AttributeError(name)


def _sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + memoryview(a).cast('B')).hexdigest()


def content_hash(arrays):
    """SHA-256 of one array, or of a mapping name → array (sorted names); dtype and shape are part of the hash."""
    if isinstance(arrays, Mapping):
        h = hashlib.sha256()
        for name in sorted(arrays):
            h.update(name.encode())
            h.update(_sha(np.asarray(arrays[name])).encode())
        return h.hexdigest()
    return _sha(np.asarray(arrays))


def _probe(prepared):
    n = len(prepared['root_mass'])
    rhs = np.random.default_rng(PROBE_SEED).standard_normal(n)
    return np.asarray(prepared['factor'].solve(rhs), np.float64)


def _memory():
    try:
        import psutil
        m = psutil.Process().memory_info()
        v = psutil.virtual_memory()
        return dict(rss_mb=m.rss / 2 ** 20, system_available_mb=v.available / 2 ** 20, system_percent=v.percent)
    except Exception as error:                     # psutil optional
        return dict(unavailable=str(error))


# ------------------------------------------------------------------------------------------------ incidents
def record_incident(what, **detail):
    """Write an incident record (never raises); returns the record with `written_to` or `write_error`."""
    rec = dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds'), pid=os.getpid(), what=what,
               memory=_memory())
    for k, v in detail.items():                     # a detail never overwrites the record's own fields
        rec[k if k not in rec else f'detail_{k}'] = v
    try:
        INCIDENT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = rec['utc'].replace(':', '').replace('.', '_')
        path = INCIDENT_DIR / f'incident_{stamp}_{os.getpid()}_{hashlib.sha256(what.encode()).hexdigest()[:6]}.json'
        path.write_text(json.dumps(rec, indent=1, default=str), encoding='utf-8')
        rec['written_to'] = str(path)
    except OSError as error:
        rec['write_error'] = str(error)
    return rec


def incidents(directory=None):
    d = Path(directory or INCIDENT_DIR)
    out = []
    for p in sorted(d.glob('incident_*.json')) if d.exists() else []:
        try:
            out.append(dict(json.loads(p.read_text(encoding='utf-8')), file=p.name))
        except (OSError, ValueError) as error:          # an unreadable record still blocks
            out.append(dict(file=p.name, unreadable=str(error)))
    return out


def check_clear(directory=None):
    """Raise G1IncidentBlocking while any incident record exists."""
    recs = incidents(directory)
    if recs:
        raise G1IncidentBlocking(f'{len(recs)} G1 incident record(s) in {Path(directory or INCIDENT_DIR)}: '
                                 + '; '.join(f"{r['file']}: {r.get('what', r.get('unreadable'))}" for r in recs[:3]))
    return True


# ------------------------------------------------------------------------------------------------ cache
class VerifiedOperatorCache(MutableMapping):
    """Mapping G1 uses for its residual operators. G1's pattern per draw is `prepared = cache.pop(key)` followed by
    `cache[key] = prepared`; the pop verifies, the re-insert of the object the pop returned is free."""

    def __init__(self):
        self._data, self._reference, self._returned = {}, {}, {}
        self.reuses = self.builds = self.reinserts = 0

    def _fingerprint(self, prepared):
        x = _probe(prepared)
        return dict(q=_sha(prepared['q']), root_mass=_sha(prepared['root_mass']), probe=_sha(x),
                    probe_finite=bool(np.isfinite(x).all()), probe_absmax=float(np.max(np.abs(x))), probe_x=x)

    @staticmethod
    def _private(prepared):
        out = dict(prepared)
        for k in READ_ONLY:
            a = np.array(prepared[k], copy=True)
            a.flags.writeable = False
            out[k] = a
        return out

    def _check(self, key, now, what):
        ref = self._reference[key]
        changed = [k for k in ('q', 'root_mass', 'probe') if now[k] != ref[k]]
        if changed:
            self._incident(key, f'{what}: {changed}', now, ref)

    def __setitem__(self, key, prepared):
        if key in self._returned and prepared is self._returned[key]:
            self._data[key] = prepared                  # what the last verified read returned: read-only, unchanged
            self.reinserts += 1
            return
        fp = self._fingerprint(prepared)
        if not fp['probe_finite']:
            self._incident(key, 'new operator gives a non-finite probe solve', fp, None)
        if key in self._reference:                      # rebuilt after eviction, or a foreign object: same operator
            self._check(key, fp, 'operator inserted for an existing key differs from its first build')
        else:
            self._reference[key] = fp
        private = self._private(prepared)
        self._data[key] = private
        self._returned[key] = private
        self.builds += 1

    def __getitem__(self, key):
        prepared = self._data[key]
        self._check(key, self._fingerprint(prepared), 'cached operator changed')
        self.reuses += 1
        self._returned[key] = prepared
        return prepared

    def __contains__(self, key):                  # membership must not count as a reuse or re-verify
        return key in self._data

    def __delitem__(self, key):                   # the first-build reference stays for the life of the process
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def _incident(self, key, what, now, ref):
        detail = dict(key=key, builds=self.builds, reuses=self.reuses, reinserts=self.reinserts,
                      now={k: v for k, v in now.items() if k != 'probe_x'},
                      reference=None if ref is None else {k: v for k, v in ref.items() if k != 'probe_x'})
        if ref is not None:
            d = now['probe_x'] - ref['probe_x']
            detail['probe_diff'] = dict(max_abs=float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else None,
                                        n_nonfinite_now=int((~np.isfinite(now['probe_x'])).sum()),
                                        n_changed=int(np.sum(now['probe_x'] != ref['probe_x'])))
        rec = record_incident(what, kind='operator_cache', **detail)
        raise G1OperatorCacheCorrupted(json.dumps({k: rec[k] for k in ('what', 'pid', 'builds', 'reuses')}))


def install(simulator):
    """Guard a G1 simulator: draws pinned to BLAS_THREADS, verified residual-operator cache. Returns the cache.
    Idempotent."""
    from Simulation_G1.g1_simulation_core import G1SourceSimulator
    guarded = _guarded_class()
    if type(simulator) is G1SourceSimulator:
        simulator.__class__ = guarded               # same object and state; only the draw methods gain the pin
    elif not isinstance(simulator, guarded):
        raise TypeError(f'g1_guard.install expects a G1SourceSimulator, got {type(simulator).__name__}')
    cache = getattr(simulator, '_multiscale_operator_cache', None)
    if isinstance(cache, VerifiedOperatorCache):
        return cache
    new = VerifiedOperatorCache()
    for k, v in (cache or {}).items():              # carry existing entries over (verified from now on)
        new[k] = v
    simulator._multiscale_operator_cache = new
    return new


def assert_guarded(simulator):
    """Refuse a G1 simulator without the verified cache or the thread pin (the guard is always on)."""
    if not (isinstance(getattr(simulator, '_multiscale_operator_cache', None), VerifiedOperatorCache)
            and isinstance(simulator, _guarded_class())):
        raise G1IncidentBlocking('G1 simulator without the T1.11 guard (Simulation_Common.g1_guard.install)')
    return simulator
