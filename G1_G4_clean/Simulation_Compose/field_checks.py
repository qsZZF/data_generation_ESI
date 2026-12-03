"""Checks of the generated cortical field (T2.07 cross-atlas continuity, T2.09 composed-field report).

Normalized boundary jump (both tasks): for every mesh edge e = (i, j) with length l_e, the jump is
j_e = rms_t(x_i(t) - x_j(t)) / l_e. For a set of boundary edges B (edges whose two vertices carry different labels of
an atlas, or that cross the support edge of a generated component) the contrast is
    mean(j over B) / mean(j over the edges next to B that do not cross it)
so it is normalized by the local gradient, the local edge length and the amplitude. A field that is smooth across B
gives about 1; a field that steps at B gives much more. The absolute jump (|step| > 30 % of the field peak) is a
diagnostic only.

Composed-field report (T2.09): constant-mode share, effective rank, interhemispheric correlation (hemisphere means;
homologous vertices by mirrored fsaverage sphere, approximate), spatial energy per temporal band by LBO mode group,
and multi-source separation (half-max supports and centre distance).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

ATLAS_NAMES = ('Desikan-Killiany', 'Destrieux', 'Schaefer_200_7net', 'Schaefer_400_17net', 'Yeo 7 Networks',
               'Yeo 17 Networks')
CONTRAST_LIMIT = 1.5            # declared before the T2.07/T2.09 runs: median contrast per family and boundary set
ABS_JUMP_DIAGNOSTIC = 0.3
BANDS = dict(delta=(1.0, 4.0), theta=(4.0, 8.0), alpha=(8.0, 13.0), beta=(13.0, 30.0), gamma_low=(30.0, 45.0))
MODE_GROUPS = ((0, 10), (10, 50), (50, 500))


# ------------------------------------------------------------------------------------------------ atlases
def _text(f, ref):
    return ''.join(chr(int(c)) for c in np.asarray(f[ref]).flat)


def load_atlases(cortex_path, n_vertices, names=ATLAS_NAMES, aal_dir=None, fs994_path=None):
    """Vertex labels (-1 = unlabelled) for held-out atlases: the Brainstorm atlases embedded in the cortex file, plus
    AAL78 (G4's atlas) and the 994-region G2 map when given."""
    import h5py
    out = {}
    with h5py.File(cortex_path, 'r') as f:
        atlas = f['Cortex_FS_20k/Atlas']
        all_names = [_text(f, r) for r in np.asarray(atlas['Name']).flat]
        for name in names:
            scouts = f[np.asarray(atlas['Scouts']).flat[all_names.index(name)]]
            labels = -np.ones(n_vertices, np.int64)
            for k, (lab_ref, v_ref) in enumerate(zip(np.asarray(scouts['Label']).flat, np.asarray(scouts['Vertices']).flat)):
                label = _text(f, lab_ref).lower()
                if label.startswith(('unknown', 'corpuscallosum', 'background', 'medial_wall', 'medial wall')):
                    continue
                labels[np.asarray(f[v_ref], int).ravel() - 1] = k
            out[name] = labels
    if aal_dir is not None:
        import nibabel as nib
        parts = []
        for h, offset in (('lh', 0), ('rh', 1000)):
            lab, _, _ = nib.freesurfer.read_annot(str(Path(aal_dir) / f'{h}.aal78_cortical.annot'))
            parts.append(np.where(lab > 0, lab + offset, -1))
        out['AAL78 (G4)'] = np.concatenate(parts).astype(np.int64)
    if fs994_path is not None:
        import h5py
        with h5py.File(fs994_path, 'r') as f:
            w = f['Wnmm2source']
            m = sparse.csc_matrix((np.asarray(w['data']), np.asarray(w['ir']), np.asarray(w['jc'])))
        m = m.tocsr() if m.shape[0] == n_vertices else m.T.tocsr()
        has = np.asarray(abs(m).sum(axis=1)).ravel() > 0
        out['FS994 (G2)'] = np.where(has, np.asarray(abs(m).argmax(axis=1)).ravel(), -1).astype(np.int64)
    return out


# ------------------------------------------------------------------------------------------------ jumps
class EdgeSet:
    def __init__(self, geometry):
        upper = sparse.triu(geometry.graph).tocoo()
        keep = geometry.mask[upper.row] & geometry.mask[upper.col]
        self.i, self.j, self.length = upper.row[keep], upper.col[keep], upper.data[keep]
        n = geometry.n_vertices
        self.n = n
        # vertex -> incident edges
        e = np.arange(len(self.i))
        self.incidence = sparse.csr_matrix((np.ones(2 * len(e)), (np.concatenate([self.i, self.j]), np.concatenate([e, e]))),
                                           shape=(n, len(e)))

    def jumps(self, field):
        diff = field[self.i] - field[self.j]
        if diff.ndim == 2:
            diff = np.sqrt(np.mean(diff ** 2, axis=1))
        else:
            diff = np.abs(diff)
        return diff / self.length, diff

    def neighbours(self, boundary):
        """Edges sharing a vertex with a boundary edge, minus the boundary edges."""
        verts = np.zeros(self.n, bool)
        verts[self.i[boundary]] = True
        verts[self.j[boundary]] = True
        near = np.asarray(self.incidence[verts].sum(axis=0)).ravel() > 0
        return near & ~boundary


def label_boundary(edges, labels):
    li, lj = labels[edges.i], labels[edges.j]
    return (li >= 0) & (lj >= 0) & (li != lj)


def support_boundary(edges, support):
    return support[edges.i] != support[edges.j]


def contrast(edges, jumps, boundary):
    if not boundary.any():
        return None
    near = edges.neighbours(boundary)
    if not near.any():
        return None
    ref, at = jumps[near].mean(), jumps[boundary].mean()
    if ref <= 0:
        return float('inf') if at > 0 else None          # a pure step: flat on both sides
    return float(at / ref)


def abs_jump_share(edges, abs_diff, boundary, peak):
    if not boundary.any() or peak <= 0:
        return None
    return float(np.mean(abs_diff[boundary] > ABS_JUMP_DIAGNOSTIC * peak))


# ------------------------------------------------------------------------------------------------ composed field
def mirror_index(geometry):
    from scipy.spatial import cKDTree
    n = geometry.n_vertices // 2
    s = geometry.data['sphere']
    _, j = cKDTree(s[n:]).query(s[:n] * np.array([-1.0, 1.0, 1.0]))
    return j + n


def band_filter(field, srate, band):
    spec = np.fft.rfft(field, axis=1)
    f = np.fft.rfftfreq(field.shape[1], 1.0 / srate)
    spec[:, (f < band[0]) | (f >= band[1])] = 0
    return np.fft.irfft(spec, n=field.shape[1], axis=1)


def composed_report(geometry, field, srate, mirror=None):
    """Per-sample descriptors of a cortical field (vertices x time)."""
    m = geometry.mass * geometry.mask
    w = m / m.sum()
    x = field * geometry.mask[:, None]
    total = float(np.sum(w[:, None] * x ** 2))
    if total <= 0:
        return None
    c = w @ x
    out = dict(constant_mode_share=float(np.sum(c ** 2) / x.shape[1] / (total / x.shape[1])))
    sv = np.linalg.svd(np.sqrt(w)[:, None] * (x - x.mean(axis=1, keepdims=True)), compute_uv=False) ** 2
    out['effective_rank'] = float(sv.sum() ** 2 / np.sum(sv ** 2)) if sv.sum() > 0 else 0.0
    n = geometry.n_vertices // 2
    hemi = geometry.hemisphere
    lh = (w * (hemi == 0)) @ x / max(w[hemi == 0].sum(), 1e-12)
    rh = (w * (hemi == 1)) @ x / max(w[hemi == 1].sum(), 1e-12)
    out['hemisphere_mean_corr'] = float(np.corrcoef(lh, rh)[0, 1]) if lh.std() > 0 and rh.std() > 0 else None
    if mirror is not None:
        left = np.flatnonzero(geometry.mask[:n] & geometry.mask[mirror])
        a, b = x[left].ravel(), x[mirror[left]].ravel()
        out['homologous_vertex_corr'] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    phi, mass = geometry.phi, geometry.mass
    bands = {}
    for name, band in BANDS.items():
        xb = band_filter(x, srate, band)
        energy = float(np.sum(mass[:, None] * xb ** 2))
        if energy <= 0:
            bands[name] = None
            continue
        coeff = phi.T @ (mass[:, None] * xb)                     # M-orthonormal modes, both hemispheres
        rank = geometry.mode_rank
        row = dict(power_share=energy / float(np.sum(mass[:, None] * x ** 2)))
        for lo, hi in MODE_GROUPS:
            sel = (rank >= lo) & (rank < hi)
            row[f'modes_{lo}_{hi}'] = float(np.sum(coeff[sel] ** 2) / energy)
        row['beyond_500_modes'] = max(0.0, 1.0 - sum(row[f'modes_{lo}_{hi}'] for lo, hi in MODE_GROUPS))
        bands[name] = row
    out['bands'] = bands
    return out


def slot_separation(geometry, slots):
    """Pairwise separation of local slots: Dice of half-max supports and centre distance over the sum of half-max
    radii (>= 1: centres farther apart than the two half-max radii). Non-overlap = Dice 0."""
    if len(slots) < 2:
        return []
    supports = []
    for s in slots:
        w = np.abs(np.asarray(s['weights'], float))
        sup = np.zeros(geometry.n_vertices, bool)
        sup[np.asarray(s['indices'])[w >= 0.5 * w.max()]] = True
        supports.append(sup)
    out = []
    half = np.sqrt(2 * np.log(2))
    for a in range(len(slots)):
        d = geometry.geodesic(slots[a]['centre'], np.inf)
        for b in range(a + 1, len(slots)):
            inter = np.sum(supports[a] & supports[b])
            dice = 2 * inter / max(supports[a].sum() + supports[b].sum(), 1)
            r = half * (slots[a]['sigma_mm'] + slots[b]['sigma_mm'])
            dist = d[slots[b]['centre']]
            out.append(dict(dice_half_max=float(dice), centre_distance_mm=float(dist),
                            separation_ratio=float(dist / r) if np.isfinite(dist) else None,
                            same_hemisphere=bool(np.isfinite(dist))))
    return out
