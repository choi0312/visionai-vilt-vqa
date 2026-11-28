"""Download only the fixed 120 public COCO photos and verify their hashes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,json,hashlib,time,urllib.request
ROOT=Path(os.environ.get('VISIONAI_ROOT',str(Path(__file__).resolve().parents[1])));D=ROOT/'data'
def fetch(r):
 p=D/r['file_name']
 if not p.exists():
  for k in range(4):
   try:p.write_bytes(urllib.request.urlopen(r['url'],timeout=45).read());break
   except Exception:
    if k==3:raise
    time.sleep(k+1)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],r['image_id']
 return r['bytes']
manifest=json.loads((D/'manifest.json').read_text())
with ThreadPoolExecutor(max_workers=8) as pool:sizes=list(pool.map(fetch,manifest['images']))
print('IMAGES_VERIFIED',len(sizes),sum(sizes))
