"""Audit actual eye-height landscape/standard render outputs. Never synthesize
new content, crop best angles, or treat no-reference images as photoreal QA.
Assemble only completed real outputs; retain per-camera mode/pose and hashes."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,hashlib,numpy as np,sys
p=Path('quality-pilot-387')
series=sys.argv[1] if len(sys.argv)>1 else 'integrated-physical-925-actual'
d=p/series;rows=[]
for f in sorted(d.glob('*-oidn.png')):
 key=f.name[:-len('-oidn.png')];raw=d/(key+'.png');meta=d/(key+'-report.json')
 assert raw.exists(),f'No original raw output: {raw}'
 if not meta.exists():continue
 q=json.load(open(meta));assert q['actual'] and q['verifiedEnvelope'] and q['case']==key
 im=Image.open(f);assert list(im.size)==q['resolution']
 with Image.open(raw) as a:assert a.size==im.size
 arr=np.asarray(im.convert('RGB'),dtype=np.float32)/255
 rows.append({'key':key,'cameraWorldM':q['cameraWorldM'],'mode':q['mode'],'heading':q['heading'],'resolution':q['resolution'],'samples':q['samples'],'rawSHA256':hashlib.sha256(raw.read_bytes()).hexdigest(),'denoisedSHA256':hashlib.sha256(f.read_bytes()).hexdigest(),'displayMean':float(arr.mean()),'nearBlackPixelFraction':float((arr.max(-1)<.025).mean()),'nearClipPixelFraction':float((arr.min(-1)>.985).mean())})
assert rows
W=640;H=400 if series.endswith('935-actual') else 675;count=len(rows);cols=min(count,3);grid=Image.new('RGB',(W*cols,H*((count+cols-1)//cols)),'#171717');draw=ImageDraw.Draw(grid)
for i,q in enumerate(rows):
 im=Image.open(d/(q['key']+'-oidn.png')).convert('RGB');im.thumbnail((W,H-29));x=(i%cols)*W;y=(i//cols)*H;grid.paste(im,(x+(W-im.width)//2,y));draw.text((x+8,y+H-22),f"{q['key']} | {q['resolution'][0]}x{q['resolution'][1]} | actual render",fill='white')
grid.save(d/'view-grid-private.jpg',quality=94);(d/'audit-936-public.json').write_text(json.dumps({'completedActualViews':len(rows),'rows':rows,'limits':'Actual scene renders at independently selected walk-envelope positions. No matched reference at these eye heights. Display statistics diagnose exposure only, not lifelike realism.'},indent=2));print('Actual images audited:',len(rows))
