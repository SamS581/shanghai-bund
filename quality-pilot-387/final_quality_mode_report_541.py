"""Record actual final physical quality-mode render results, no new realism claim."""
from pathlib import Path
import json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');q=p/'integrated-city-504/final535';day=q/'01-100-north-day.png';night=q/'02-229.18-east-night.png';dusk=p/'route-quality-537/-160-east-dusk-lat0-768-route-smooth-virtual-water.png'
reports=json.load(open(q/'report.json'));quality=json.load(open(p/'route-quality-537/-160-east-dusk-lat0-768-route-smooth-virtual-water-report.json'))
assert all(f.exists() and f.stat().st_size>10000 for f in [day,night,dusk]);assert len(reports)==2 and all(r['actualRender'] for r in reports)
r={'actualModeCompatibilityRenders':reports+[quality],'selectedPhysicalScene':'535 diverse physical scene','selectedDuskFarAppearance':'route-smooth-virtual-water','limits':'Actual offline render compatibility of day/dusk/night only. Dusk has the new local city/water appearance. Day/night use prior fixed physical geometry, sparse mode-specific colors. Near geometry, crowds, foliage, lighting, silhouette gaps and overall realism visibly incomplete; interactive delivery not verified.'};(q/'final-mode-report-public.json').write_text(json.dumps(r,indent=2))
files=[]
for label,f in [('DAY | north along promenade',day),('DUSK | east from southern station',dusk),('NIGHT | east from northern station',night)]:
 oidn=f.with_name(f.stem+'-oidn.png');files.append((label,oidn if oidn.exists() else f))
g=Image.new('RGB',(1920,680),(20,23,27));d=ImageDraw.Draw(g)
for i,(lab,f) in enumerate(files):d.text((i*640+10,10),lab,fill='white');g.paste(Image.open(f).convert('RGB').resize((640,640),Image.Resampling.LANCZOS),(i*640,35))
g.save(q/'final-three-modes-private.jpg',quality=94);print(r)
