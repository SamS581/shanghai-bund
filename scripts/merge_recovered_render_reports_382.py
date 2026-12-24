"""Merge independent offline render batches after workspace recovery. Require
exact frozen cases, fully settled sort, no errors/network and navigation
parity. Do not infer any missing render. Keep existing results untouched."""
from pathlib import Path
import json,sys,shutil
from PIL import Image
root=Path(sys.argv[1]);cases=json.load(open(root/sys.argv[2]));dst=root/sys.argv[3];src=root/sys.argv[4];a=json.load(open(dst/'report.json'));b=json.load(open(src/'report.json'));assert all(not r['errors'] and not r['network'] and r['navigation']['violations']==0 for r in [a,b]);assert a['navigation']['count']==b['navigation']['count']==4958;assert abs(a['navigation']['minClearance']-b['navigation']['minClearance'])<1e-6 and abs(a['navigation']['minWidth']-b['navigation']['minWidth'])<1e-6
expected=[q['label'] for q in cases];lookup={}
for d,r in [(dst,a),(src,b)]:
 for q in r['results']:
  s=q['sort'];assert s['active']>0 and not s['dirty'] and not s['sorting'] and s['displayVersion']==s['currentVersion'];assert q['case'] in expected and q['case'] not in lookup;assert Image.open(d/(q['case']+'.png')).size==(192,192);assert q['scene']['lightingMode']==next(c['mode'] for c in cases if c['label']==q['case']);lookup[q['case']]=(q,d)
assert set(lookup)==set(expected),(list(lookup),expected)
for key in expected:
 q,d=lookup[key]
 if d!=dst:shutil.copyfile(d/(key+'.png'),dst/(key+'.png'))
a['results']=[lookup[key][0] for key in expected];tmp=dst/'report.tmp';tmp.write_text(json.dumps(a,indent=2));tmp.replace(dst/'report.json');print('verified merged',expected)
