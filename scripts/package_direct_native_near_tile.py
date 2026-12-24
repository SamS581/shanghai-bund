"""Package separate near RGB training and wholly withheld alpha evaluation
from a native direct tile. Verify image/pose counts and role separation."""
import argparse,json,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('prefix');a=p.parse_args();m=json.load(open(a.root/'manifest.json'));train=[v for v in m['views'] if v['role']=='train'];hold=[v for v in m['views'] if v['role']=='holdout'];assert not {v['photoId'] for v in train}&{v['photoId'] for v in hold};assert len(train)==m['trainingViews'] and len(hold)==m['holdoutViews']
for role,vv in [('train',train),('holdout',hold)]:
 d={**m,'views':vv};dest=a.prefix+'-'+role+'.zip';assert len(list((a.root/role/'images').iterdir()))==len(vv)
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  z.writestr('manifest.json',json.dumps(d,indent=2))
  for f in (a.root/role).rglob('*'):
   if f.is_file():z.write(f,str(f.relative_to(a.root)))
 print(dest,Path(dest).stat().st_size,flush=True)
