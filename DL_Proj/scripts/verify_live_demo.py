"""Verify a frozen comparison input through the running real HTTP service."""
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / 'work_comparison_v1/manifest.json').read_text())
    sample = next(s for s in manifest['samples'] if s['id'] == 'src_PocketKnife2_v008')
    dest = ROOT / 'work_comparison_v1/live_check'
    dest.mkdir(exist_ok=True)
    rgb = np.asarray(Image.open(ROOT / sample['input']).convert('RGB'))
    mask = np.asarray(Image.open(ROOT / sample['mask']).convert('L'))
    rgba = np.dstack((rgb, mask))
    buf = io.BytesIO(); Image.fromarray(rgba).save(buf, format='PNG')
    with httpx.Client(base_url='http://127.0.0.1:8000', timeout=120) as client:
        health = client.get('/api/health'); health.raise_for_status()
        assert health.json()['checkpoint_sha256'] == next(m['sha256'] for m in manifest['models'] if m['id']=='region_pilot')
        r = client.post('/api/assets', data={'role':'threat'}, files={'file':('ct.png',buf.getvalue(),'image/png')})
        r.raise_for_status(); asset = r.json()
        r = client.post('/api/colorizations', json={'asset_id':asset['id'],'mask_id':asset['mask']['id']})
        r.raise_for_status(); job = r.json(); start = time.monotonic()
        while job['state'] in ('queued','running'):
            if time.monotonic()-start > 120: raise TimeoutError(job)
            time.sleep(.2)
            r = client.get('/api/jobs/'+job['id']); r.raise_for_status(); job = r.json()
        assert job['state']=='succeeded', job
        r = client.get('/api/assets/'+job['result']['id']+'/image.png'); r.raise_for_status()
        (dest/'live_output.png').write_bytes(r.content)
    actual = np.asarray(Image.open(io.BytesIO(r.content)).convert('RGB'))
    expected = np.asarray(Image.open(ROOT / sample['outputs']['region_pilot']['raw']).convert('RGB'))
    delta = int(np.abs(actual.astype(int)-expected.astype(int)).max())
    result = dict(created=datetime.now(timezone.utc).isoformat(),sample_id=sample['id'],
                  pixel_identical=delta==0,max_abs_difference=delta,input=sample['input'],mask=sample['mask'],
                  output=(dest/'live_output.png').relative_to(ROOT).as_posix(),health=health.json(),job=job)
    (dest/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Live HTTP versus frozen pilot: maximum pixel difference',delta)
    assert delta==0, 'Live/offline mismatch; inspect verification.json'


if __name__=='__main__': main()
