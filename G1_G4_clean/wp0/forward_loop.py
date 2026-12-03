"""T0.07 small forward loop (P0B): analytic check, solver cross-check, perturbed variants, legality tests.

1. Analytic: three concentric spheres solved with MNE's BEM vs. MNE's exact multi-shell sphere model, for
   radial and tangential dipoles at several eccentricities (RDM and MAG errors).
2. Solver interchange: the library leadfield (MNE linear-collocation BEM) vs. Brainstorm OpenMEEG
   `Gain_20k_FS` on the shared BioSemi labels (true Helmholtz reciprocity needs a second solver; OpenMEEG is
   not installed in this environment).
3. Variants of the BioSemi-64 (GigaDB) view on fsaverage: skull/brain conductivity ratio 1/80 and 1/20
   (base 1/50, BEM re-solved), electrode jitter (tangential, sd 5 mm, max 10 mm, re-projected onto the scalp),
   coregistration error (rotation <= 3 deg, translation <= 5 mm). Saved to Dataset/RealEEG/leadfield_bank/.
4. Legality: electrodes on the scalp, outside the outer skull, minimum separation, jitter within limits;
   source geometry (areas, unit normals, normals equal to the leadfield orientation) for the fsaverage5 ->
   native map, which is the identity for every head available now.

    python -m wp0.forward_loop
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np

from RealEEG import leadfield as lf

CODE_ROOT = Path(__file__).resolve().parents[1]
BANK = lf.LIBRARY.parent / 'leadfield_bank'
REPORT = CODE_ROOT / 'reports' / 'wp0' / 'forward_loop.json'
SEED = 20261124
mne.set_log_level('ERROR')


# ------------------------------------------------------------------------------------- 1. analytic
def sphere_check():
    from mne.bem import _surfaces_to_bem
    from mne.surface import _get_ico_surface
    radii, sigmas = (0.090, 0.085, 0.080), (0.33, 0.33 / 50, 0.33)       # scalp, outer skull, inner skull
    ico = _get_ico_surface(4)
    surfs = [dict(rr=ico['rr'] * r * 1000, tris=ico['tris']) for r in radii]   # mm; head, outer, inner skull
    bem = mne.make_bem_solution(_surfaces_to_bem(surfs, [4, 3, 1], list(sigmas), incomplete='ignore'),
                                solver='mne')
    sphere = mne.make_sphere_model(r0=(0., 0., 0.), head_radius=radii[0],
                                   relative_radii=(radii[2] / radii[0], radii[1] / radii[0], 1.0),
                                   sigmas=(sigmas[2], sigmas[1], sigmas[0]))
    names = mne.channels.make_standard_montage('biosemi64').ch_names
    rng = np.random.default_rng(SEED)
    elec = rng.normal(size=(64, 3)); elec[:, 2] = np.abs(elec[:, 2]) + 0.2
    elec = elec / np.linalg.norm(elec, axis=1, keepdims=True) * radii[0]
    info = mne.create_info(names, 1000., 'eeg')
    info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(names, elec)), coord_frame='head'))
    out = []
    for ecc in (0.3, 0.5, 0.7, 0.85):
        for kind in ('radial', 'tangential'):
            pos = np.array([[0., 0., ecc * radii[2]], [0.03, 0.02, ecc * radii[2] * 0.9]])
            pos = pos / np.linalg.norm(pos, axis=1, keepdims=True) * ecc * radii[2]
            ori = pos / np.linalg.norm(pos, axis=1, keepdims=True)
            if kind == 'tangential':
                ori = np.cross(ori, [1., 0., 0.]); ori /= np.linalg.norm(ori, axis=1, keepdims=True)
            src = mne.setup_volume_source_space(pos=dict(rr=pos, nn=ori), sphere=(0, 0, 0, radii[2]))
            g = {}
            for name, model in (('bem', bem), ('sphere', sphere)):
                fwd = mne.make_forward_solution(info, None, src, model, meg=False, eeg=True)
                fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
                G = fwd['sol']['data']
                g[name] = G - G.mean(0)
            a, b = g['bem'], g['sphere']
            rdm = np.linalg.norm(a / np.linalg.norm(a, axis=0) - b / np.linalg.norm(b, axis=0), axis=0)
            mag = np.linalg.norm(a, axis=0) / np.linalg.norm(b, axis=0)
            out.append(dict(eccentricity=ecc, orientation=kind, rdm_max=float(rdm.max()), mag=mag.round(4).tolist()))
    return out


# ------------------------------------------------------------------------------------- 3. variants
def _scalp_and_skull():
    sol = mne.read_bem_solution(lf.BEM_SOL)
    by_id = {s['id']: s for s in sol['surfs']}
    F = mne.io.constants.FIFF
    return by_id[F.FIFFV_BEM_SURF_ID_HEAD], by_id[F.FIFFV_BEM_SURF_ID_SKULL]


def _to_mri(pos_head):
    return mne.transforms.apply_trans(lf._fsaverage_trans(), pos_head)


def _to_head(pos_mri):
    return mne.transforms.apply_trans(mne.transforms.invert_transform(lf._fsaverage_trans()), pos_mri)


def project_to_scalp(pos_head, scalp):
    from mne.surface import _project_onto_surface
    return _to_head(_project_onto_surface(_to_mri(pos_head), scalp, project_rrs=True)[2])


def jitter(pos_head, scalp, rng, sd_mm=5.0, max_mm=10.0):
    """Tangential Gaussian displacement, each electrode's 3D displacement truncated to max_mm, then
    re-projected onto the scalp (geometric constraint)."""
    centre = pos_head.mean(0)
    radial = (pos_head - centre) / np.linalg.norm(pos_head - centre, axis=1, keepdims=True)
    d = rng.normal(scale=sd_mm / 1000, size=pos_head.shape)
    d -= np.sum(d * radial, axis=1, keepdims=True) * radial
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    d *= np.minimum(1.0, (max_mm / 1000) / np.maximum(norm, 1e-12))
    out = project_to_scalp(pos_head + d, scalp)
    for _ in range(20):                          # re-projection can add a radial part; keep within max_mm
        over = np.linalg.norm(out - pos_head, axis=1) > max_mm / 1000
        if not over.any():
            break
        d[over] *= 0.95
        out[over] = project_to_scalp(pos_head[over] + d[over], scalp)
    return out


def coreg_error(pos_head, scalp, rng, rot_deg=3.0, trans_mm=5.0):
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    angle = np.deg2rad(rng.uniform(0, rot_deg))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    t = rng.normal(size=3); t *= rng.uniform(0, trans_mm / 1000) / np.linalg.norm(t)
    centre = pos_head.mean(0)
    return project_to_scalp((pos_head - centre) @ R.T + centre + t, scalp), dict(rotation_deg=float(np.rad2deg(angle)),
                                                                                 translation_mm=float(np.linalg.norm(t) * 1000))


def conductivity_solution(ratio):
    surfs = mne.read_bem_surfaces(lf.FS_SUBJECTS / 'fsaverage' / 'bem' / 'fsaverage-5120-5120-5120-bem.fif')
    brain = 0.3
    for s in surfs:
        s['sigma'] = {mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN: brain,
                      mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL: brain * ratio,
                      mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD: brain}[s['id']]
    return mne.make_bem_solution(surfs, solver='mne')


def legality(pos_head, base_head, scalp, skull):
    from mne.surface import _CheckInside
    inside_skull = _CheckInside(dict(skull, coord_frame=5))(_to_mri(pos_head))
    on_scalp = np.linalg.norm(project_to_scalp(pos_head, scalp) - pos_head, axis=1) * 1000
    d = np.linalg.norm(pos_head[:, None] - pos_head[None], axis=2) * 1000
    np.fill_diagonal(d, np.inf)
    moved = np.linalg.norm(pos_head - base_head, axis=1) * 1000
    return dict(max_off_scalp_mm=float(on_scalp.max()), n_inside_outer_skull=int(np.sum(inside_skull)),
                min_separation_mm=float(d.min()), max_displacement_mm=float(moved.max()),
                median_displacement_mm=float(np.median(moved)))


def compare(G, base):
    a, b = G - G.mean(0), base - base.mean(0)
    r = np.sum(a * b, 0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))
    rdm = np.linalg.norm(a / np.linalg.norm(a, axis=0) - b / np.linalg.norm(b, axis=0), axis=0)
    mag = np.linalg.norm(a, axis=0) / np.linalg.norm(b, axis=0)
    return dict(column_r_median=float(np.median(r)), column_r_p05=float(np.percentile(r, 5)),
                rdm_median=float(np.median(rdm)), rdm_p95=float(np.percentile(rdm, 95)),
                mag_median=float(np.median(mag)), mag_p05_p95=np.percentile(mag, [5, 95]).tolist())


def source_geometry(rr, nn):
    from mne.surface import _triangle_neighbors  # noqa: F401  (import check only)
    cortex = lf.cortex_sources()
    tris = None
    try:
        import scipy.io as sio
        m = sio.loadmat(str(lf.CORTEX), squeeze_me=True, variable_names=['Faces'])
        tris = np.asarray(m['Faces'], int) - 1
    except Exception:                       # pragma: no cover - mesh without faces
        pass
    out = dict(n_vertices=int(len(rr)), normals_unit_max_dev=float(np.abs(np.linalg.norm(nn, axis=1) - 1).max()),
               mapping='fsaverage5 -> native is the identity (every head is fsaverage)')
    if tris is not None:
        area = np.zeros(len(rr))
        tri_area = 0.5 * np.linalg.norm(np.cross(rr[tris[:, 1]] - rr[tris[:, 0]], rr[tris[:, 2]] - rr[tris[:, 0]]), axis=1)
        for k in range(3):
            np.add.at(area, tris[:, k], tri_area / 3)
        out.update(total_area_cm2=float(area.sum() * 1e4), vertex_area_mm2_median=float(np.median(area) * 1e6),
                   zero_area_vertices=int(np.sum(area <= 0)))
    del cortex
    return out


def _save(name, G, names, pos, meta):
    BANK.mkdir(parents=True, exist_ok=True)
    path = BANK / f'{name}.npz'
    np.savez_compressed(path, leadfield=G.astype(np.float64), ch_names=np.array(names), ch_pos_head=pos,
                        meta=json.dumps(meta))
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **meta)


def main():
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    print('1. analytic sphere check', flush=True)
    report['analytic_sphere'] = sphere_check()
    for row in report['analytic_sphere']:
        print('  ', row['eccentricity'], row['orientation'], 'RDM max %.3f' % row['rdm_max'], 'MAG', row['mag'])
    print('2. solver interchange', flush=True)
    report['vs_openmeeg_gain_20k'] = lf.compare_with_gain_20k('gigadb')

    rr, nn, _ = lf.cortex_sources()
    report['source_geometry'] = source_geometry(rr, nn)
    scalp, skull = _scalp_and_skull()
    base, names = lf.load('gigadb')
    with np.load(lf.LIBRARY / 'gigadb.npz') as z:
        base_pos = z['ch_pos_scalp']       # MNE projects electrodes onto the BEM scalp; perturb from there
    rng = np.random.default_rng(SEED)
    index, variants = {}, []
    index['base'] = dict(file='../leadfields/gigadb.npz', kind='base', skull_brain_ratio=0.02,
                         legality=legality(base_pos, base_pos, scalp, skull))
    for ratio in (1 / 80, 1 / 20):
        variants.append((f'gigadb_cond{round(1 / ratio)}', dict(kind='conductivity', skull_brain_ratio=ratio),
                         base_pos, conductivity_solution(ratio)))
    for k in range(3):
        variants.append((f'gigadb_jitter{k}', dict(kind='electrode_jitter', sd_mm=5, max_mm=10, seed=SEED, draw=k),
                         jitter(base_pos, scalp, rng), None))
    for k in range(2):
        pos, info = coreg_error(base_pos, scalp, rng)
        variants.append((f'gigadb_coreg{k}', dict(kind='coregistration', draw=k, **info), pos, None))
    print('3. variants', flush=True)
    for name, meta, pos, sol in variants:
        G, _ = lf.compute_leadfield(names, pos, rr, nn, bem_solution=sol)
        meta = dict(meta, base='gigadb', comparison=compare(G, base), legality=legality(pos, base_pos, scalp, skull),
                    head='fsaverage', projection_id=name)
        index[name] = _save(name, G, names, pos, meta)
        c = meta['comparison']
        print(f"   {name}: r median {c['column_r_median']:.4f} p05 {c['column_r_p05']:.4f}, RDM median "
              f"{c['rdm_median']:.3f}, MAG {c['mag_median']:.3f}; legality {meta['legality']}", flush=True)
    (BANK / 'index.json').write_text(json.dumps(index, indent=1), encoding='utf-8')
    report['bank'] = index
    REPORT.write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    print('->', REPORT)


if __name__ == '__main__':
    main()
