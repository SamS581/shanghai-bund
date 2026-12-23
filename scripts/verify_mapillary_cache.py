"""Validate original-resolution cache against the public 199-frame route selection."""
import argparse,hashlib,json,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
catalog=json.loads((a.cache/'catalog.json').read_text())
selected=[r for r in catalog if -240<=(31.2397-r['computed_geometry']['coordinates'][1])*111195<=330]
def check(row):
    id=str(row['id']);jpg=a.cache/(id+'.jpg');meta=a.cache/(id+'.json')
    try:
        m=json.loads(meta.read_text());data=jpg.read_bytes()
        assert hashlib.sha256(data).hexdigest()==m['image']['sha256']
        with Image.open(jpg) as im:
            assert im.size==(7680,3840);im.load()
        return {'id':id,'bytes':len(data),'sha256':m['image']['sha256'],'verified':True}
    except (OSError,ValueError,KeyError,AssertionError):
        return {'id':id,'verified':False}
with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(check,selected))
report={'resolution':[7680,3840],'selected':len(results),'fullyDecodedAndHashVerified':sum(r['verified'] for r in results),'bytes':sum(r.get('bytes',0) for r in results),'records':results,'source':'Public Mapillary images, Nov 20 2026, andreymaznyak, CC BY-SA 4.0. No original images, credentials or signed URLs included.'}
a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='records'})
if report['fullyDecodedAndHashVerified']!=len(selected):raise SystemExit(1)
