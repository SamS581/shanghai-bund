"""Retrieve the privacy-blurred, CC BY-SA 4.0 KartaView input frames from the
documented public CDN URLs and verify against the recorded hashes."""
from pathlib import Path
import argparse,json,urllib.request,hashlib
p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
manifest=json.loads(Path('data/reconstruction/kartaview-waterfront-sources.json').read_text())
for item in manifest['images']:
 dest=a.output/item['name']
 if not dest.exists():
  with urllib.request.urlopen(item['processedUrl'],timeout=45) as r:b=r.read()
  if hashlib.sha256(b).hexdigest()!=item['sha256']:raise RuntimeError('Source changed: '+item['name'])
  dest.write_bytes(b)
 else:
  assert hashlib.sha256(dest.read_bytes()).hexdigest()==item['sha256']
 print(item['name'])
