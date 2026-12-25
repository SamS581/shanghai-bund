"""Merge exact completed immutable source manifests after private backup restore."""
import json
from pathlib import Path
p=Path('quality-pilot-387/skyline-route-525');rows={};limits=''
files=sorted(p.glob('manifest-part-*-private.json'))
if (p/'manifest-private.json').exists():files+=[p/'manifest-private.json']
for f in files:
 a=json.load(open(f));limits=a['limits']
 for q in a['sources']:
  k=q['sourceId'];assert q['role']=='train'
  if all((p/(k+s)).exists() and (p/(k+s)).stat().st_size>100 for s in ('-city.webp','-water.webp','-confidence.png','-depth-private.npz')):rows[k]=q
(p/'manifest-private.json').write_text(json.dumps({'sources':sorted(rows.values(),key=lambda q:q['C'][2]),'limits':limits},indent=2));print('restored',len(rows),'verified complete source records')
