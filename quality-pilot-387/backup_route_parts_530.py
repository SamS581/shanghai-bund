"""Snapshot only completed immutable route source files; zip incremental
parts and checksum. Manifest snapshot records exact completed source list."""
from pathlib import Path
import json,zipfile,hashlib,sys
p=Path('quality-pilot-387/skyline-route-525');m=json.load(open(p/'manifest-private.json'));rows=m['sources'];part=sys.argv[1];prior=set()
for path in sorted(Path.cwd().glob('route-backup-*-ids.json')):
 if path.name!='route-backup-'+part+'-ids.json':prior.update(json.load(open(path))['ids'])
chosen=[q for q in rows if q['sourceId'] not in prior];ids=[q['sourceId'] for q in chosen]
# Exact snapshot metadata included in incremental zip as separate file,
# so restoration can merge rather than overwrite a later complete manifest.
meta={'sources':chosen,'limits':m['limits']};mf=p/('manifest-part-'+part+'-private.json');mf.write_text(json.dumps(meta,indent=2))
z=Path('Bund-route-525-part-'+part+'-private.zip')
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as zz:
 zz.write(mf,str(mf))
 for k in ids:
  for suffix in ('-city.webp','-water.webp','-confidence.png','-depth-private.npz'):
   f=p/(k+suffix);assert f.exists() and f.stat().st_size>100;zz.write(f,str(f))
with zipfile.ZipFile(z) as zz:assert zz.testzip() is None
b=z.read_bytes();rep={'ids':ids,'count':len(ids),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'md5':hashlib.md5(b).hexdigest()};Path('route-backup-'+part+'-ids.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='ids'})
