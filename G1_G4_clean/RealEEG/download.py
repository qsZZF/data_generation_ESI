"""Download the WP0.1 real EEG datasets (resumable, size-checked).

    python -m RealEEG.download --datasets lemon eegmmidb ssvep ds000117 [--workers 6]

Layout under --root (default ESI/Dataset/RealEEG):
    LEMON/raw/EEG_Raw_BIDS_ID/sub-*.tar.gz        raw BrainVision, 2500 Hz, 62 EEG + VEOG
    LEMON/raw/EEG_Localizer_BIDS_ID/...           digitized electrode positions
    EEGMMIDB/eegmmidb-1.0.0.zip (+ extracted)     PhysioNet EDF, 160 Hz
    SSVEP_Benchmark/raw/S*.mat.7z (+ extracted)   Tsinghua benchmark, epoched, 250 Hz
    ds000117/raw/sub-XX/ses-meg/meg/*             MEG+EEG FIF runs, events, channels; ses-mri/anat T1w

Archives are kept; LEMON tars are read on the fly by the preprocessing step.
A file counts as complete when its size equals the remote size; partial files end in .part.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / 'Dataset' / 'RealEEG'
S3_NS = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
LEMON_BUCKET = 'https://fcp-indi.s3.amazonaws.com'
LEMON_PREFIX = 'data/Projects/INDI/MPI-LEMON/Compressed_tar/EEG_MPILMBB_LEMON/'
OPENNEURO_BUCKET = 'https://s3.amazonaws.com/openneuro.org'
TSINGHUA = 'https://bci.med.tsinghua.edu.cn/upload/yijun/'
PHYSIONET_ZIP = 'https://physionet-open.s3.amazonaws.com/eegmmidb/eegmmidb-1.0.0.zip'


def s3_objects(bucket: str, prefix: str):
    token = None
    while True:
        params = {'list-type': '2', 'prefix': prefix, 'max-keys': '1000'}
        if token:
            params['continuation-token'] = token
        response = requests.get(bucket, params=params, timeout=60)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for item in root.findall('s:Contents', S3_NS):
            yield item.find('s:Key', S3_NS).text, int(item.find('s:Size', S3_NS).text)
        if root.find('s:IsTruncated', S3_NS).text != 'true':
            return
        token = root.find('s:NextContinuationToken', S3_NS).text


def remote_size(url: str) -> int | None:
    response = requests.head(url, allow_redirects=True, timeout=60)
    response.raise_for_status()
    length = response.headers.get('content-length')
    return int(length) if length else None


def fetch(url: str, target: Path, size: int | None, retries: int = 5) -> str:
    if target.exists() and (size is None or target.stat().st_size == size):
        return 'skip'
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    for attempt in range(retries):
        try:
            done = part.stat().st_size if part.exists() else 0
            headers = {'Range': f'bytes={done}-'} if done else {}
            with requests.get(url, headers=headers, stream=True, timeout=120) as response:
                if done and response.status_code != 206:
                    done = 0  # server ignored the range: restart
                response.raise_for_status()
                with open(part, 'ab' if done else 'wb') as handle:
                    for chunk in response.iter_content(1 << 22):
                        handle.write(chunk)
            if size is not None and part.stat().st_size != size:
                raise IOError(f'size {part.stat().st_size} != {size}')
            part.replace(target)
            return 'ok'
        except Exception as error:  # noqa: BLE001 - retried, then reported
            if attempt == retries - 1:
                return f'FAILED {type(error).__name__}: {error}'
            time.sleep(5 * (attempt + 1))
    return 'FAILED'


def lemon_jobs(root: Path):
    for key, size in s3_objects(LEMON_BUCKET, LEMON_PREFIX):
        rel = key[len(LEMON_PREFIX):]
        if rel.startswith(('EEG_Raw_BIDS_ID/', 'EEG_Localizer_BIDS_ID/', 'EEG_Info')) and not key.endswith('/'):
            yield f'{LEMON_BUCKET}/{key}', root / 'LEMON' / 'raw' / rel, size


def ds000117_jobs(root: Path):
    keep = ('_meg.fif', '_events.tsv', '_channels.tsv', '_meg.json', '_coordsystem.json',
            '_T1w.nii.gz', '_T1w.json', '_scans.tsv', '_crosstalk_meg.fif', '_calibration_meg.dat')
    top = ('participants.tsv', 'participants.json', 'dataset_description.json', 'README',
           'task-facerecognition_meg.json')
    for key, size in s3_objects(OPENNEURO_BUCKET, 'ds000117/'):
        rel = key[len('ds000117/'):]
        if rel in top or (rel.startswith('sub-') and not rel.startswith('sub-emptyroom') and rel.endswith(keep)):
            yield f'{OPENNEURO_BUCKET}/{key}', root / 'ds000117' / 'raw' / rel, size


def ssvep_jobs(root: Path):
    names = ['64-channels.loc', 'Freq_Phase.mat', 'Readme.txt', 'Sub_info.txt'] + [f'S{i}.mat.7z' for i in range(1, 36)]
    for name in names:
        yield TSINGHUA + name, root / 'SSVEP_Benchmark' / 'raw' / name, None


def eegmmidb_jobs(root: Path):
    yield PHYSIONET_ZIP, root / 'EEGMMIDB' / 'eegmmidb-1.0.0.zip', None


JOBS = dict(lemon=lemon_jobs, ds000117=ds000117_jobs, ssvep=ssvep_jobs, eegmmidb=eegmmidb_jobs)


def extract(root: Path, datasets):
    if 'eegmmidb' in datasets:
        archive = root / 'EEGMMIDB' / 'eegmmidb-1.0.0.zip'
        out = root / 'EEGMMIDB' / 'raw'
        if archive.exists() and not (out / '.extracted').exists():
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(out)
            (out / '.extracted').write_text('ok')
    if 'ssvep' in datasets:
        import py7zr
        raw = root / 'SSVEP_Benchmark' / 'raw'
        for archive in sorted(raw.glob('S*.mat.7z')):
            if not (raw / archive.name[:-3]).exists():
                with py7zr.SevenZipFile(archive) as handle:
                    handle.extractall(raw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', choices=sorted(JOBS), default=sorted(JOBS))
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    jobs = []
    for name in args.datasets:
        listed = list(JOBS[name](args.root))
        jobs += [(name, url, target, size if size is not None else remote_size(url)) for url, target, size in listed]
        print(f'{name}: {len(listed)} files, {sum(j[3] or 0 for j in jobs if j[0] == name)/1e9:.2f} GB', flush=True)
    failures, done_bytes, start = [], 0, time.time()
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, url, target, size): (name, target, size) for name, url, target, size in jobs}
        for i, future in enumerate(cf.as_completed(futures), 1):
            name, target, size = futures[future]
            status = future.result()
            done_bytes += size or 0
            if status.startswith('FAILED'):
                failures.append(dict(dataset=name, file=str(target), status=status))
            if status.startswith('FAILED') or i % 25 == 0 or i == len(jobs):
                rate = done_bytes / max(time.time() - start, 1) / 1e6
                print(f'[{i}/{len(jobs)}] {done_bytes/1e9:.1f} GB ({rate:.0f} MB/s incl. skipped) {status} {target.name}', flush=True)
    extract(args.root, args.datasets)
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / 'download_failures.json').write_text(json.dumps(failures, indent=1))
    print(f'done; {len(failures)} failures', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
