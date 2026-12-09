"""Resume the official Qwen4 snapshot on ModelScope and verify every file."""
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

MODEL = 'Qwen/Qwen4-35B-A3B'
HOST = 'https://modelscope.cn'
root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
manifest = root / '.modelscope-files.json'

if manifest.is_file():
    files = json.loads(manifest.read_text())
else:
    response = requests.get(
        f'{HOST}/api/v1/models/{MODEL}/repo/files',
        params={'Revision':'master', 'Recursive':'true'}, timeout=(15,60),
    )
    response.raise_for_status()
    files = [
        {k:r[k] for k in ('Path','Size','Sha256','Revision')}
        for r in response.json()['Data']['Files'] if r['Type'] == 'blob'
    ]
    if sum(r['Path'].endswith('.safetensors') for r in files) != 33:
        raise ValueError('Expected the 33 official Qwen4 weight shards')
    manifest.write_text(json.dumps(files,indent=2)+'\n')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def fetch(row):
    path, size, expected, rev = (row[k] for k in ('Path','Size','Sha256','Revision'))
    dst = root/path
    if not dst.resolve().is_relative_to(root.resolve()) or not re.fullmatch('[a-f0-9]{64}',expected):
        raise ValueError(path)
    dst.parent.mkdir(parents=True,exist_ok=True)
    partial = dst.with_name(dst.name+'.incomplete')
    if dst.is_file() and dst.stat().st_size == size and digest(dst) == expected:
        print('verified existing',path,flush=True)
        return
    url = f'{HOST}/models/{MODEL}/resolve/{quote(rev, safe="")}/{quote(path)}'
    for attempt in range(5):
        try:
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset > size:
                raise ValueError(f'{path} has an oversized partial file')
            if offset < size:
                headers = {'Range':f'bytes={offset}-'} if offset else {}
                with requests.get(url,headers=headers,stream=True,timeout=(15,90)) as response:
                    response.raise_for_status()
                    if offset and (response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {offset}-{size-1}/{size}'):
                        raise IOError(f'Incorrect Content-Range for {path}')
                    with partial.open('ab' if offset else 'wb') as out:
                        for data in response.iter_content(chunk_size=8*1024*1024):
                            out.write(data)
            elif not partial.exists():
                partial.touch()
            if partial.stat().st_size != size:
                raise IOError(f'Short download for {path}')
            if digest(partial) != expected:
                partial.replace(partial.with_name(partial.name+'.bad-sha'))
                raise IOError(f'SHA-256 mismatch for {path}')
            os.replace(partial,dst)
            print('downloaded',path,size,flush=True)
            return
        except (OSError, requests.RequestException) as error:
            print('retry',path,attempt+1,str(error).split('?')[0],flush=True)
            if attempt == 4:
                raise
            time.sleep(2**attempt)

if len(sys.argv) == 4:
    rank, num_workers = map(int, sys.argv[2:])
    if not 0 <= rank < num_workers:
        raise ValueError('Invalid download partition')
    local_files = sorted(files, key=lambda row:-row['Size'])[rank::num_workers]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch,local_files))
    (root/f'.modelscope-partition-{rank}-of-{num_workers}.ready').write_text(
        json.dumps({row['Path']:row['Sha256'] for row in local_files},sort_keys=True)+'\n'
    )
    sys.exit(0)
if len(sys.argv) == 3:
    num_workers = int(sys.argv[2])
    marker_paths = [root/f'.modelscope-partition-{rank}-of-{num_workers}.ready'
                    for rank in range(num_workers)]
    while not all(path.is_file() for path in marker_paths):
        time.sleep(30)
    completed = {}
    for path in marker_paths:
        completed.update(json.loads(path.read_text()))
    if completed != {row['Path']:row['Sha256'] for row in files}:
        raise ValueError('Partition receipts do not cover the official manifest')
else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch,files))
weights = set(json.loads((root/'model.safetensors.index.json').read_text())['weight_map'].values())
if len(weights)!=33 or not all((root/path).is_file() for path in weights):
    raise ValueError('Snapshot index does not resolve all 33 shards')
(root/'MODEL-READY.json').write_text(json.dumps({'model':MODEL,'verified_shards':len(weights)})+'\n')
(root/'INCOMPLETE-MODEL.txt').unlink(missing_ok=True)
print('Model verified', flush=True)
