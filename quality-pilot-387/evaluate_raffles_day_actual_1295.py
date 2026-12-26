from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'raffles-day-1295-actual';r=p/'north-context-mapillary-1214/aia-raffles-day-1287/day-actual-ref-1295';rows=[];panels=[]
for k in ['source-holdout','walk-day','walk-translated-day']:
 fs=[d/(k+'-'+v+'-oidn.png') for v in ['base','nativeDay']];fs=[f for f in fs if f.exists()]
 if k=='source-holdout':
  fs=[r/'ref-undistorted.png']+fs
 if len(fs)<1:continue
 ims=[Image.open(f).convert('RGB') for f in fs];A=[np.asarray(x,'f4')/255 for x in ims];row={'case':k,'limits':'Outside-route source appearance only, geometry registered by source controls; other street scenery absent.' if k=='source-holdout' else 'Unmatched walking-eye actual render.'}
 if k=='source-holdout' and len(A)==3:
  row['regions']={}
  for n in ['east','west']:
   M=np.array(Image.open(r/(n+'-visible-mask.png')))>0;x,y=[float(abs(a[M]-A[0][M]).mean()) for a in A[1:]];row['regions'][n]={'pixels':int(M.sum()),'priorMAE':x,'candidateMAE':y,'relativeImprovementPct':100*(1-y/max(x,1e-8))}
 rows.append(row);proof=Image.new('RGB',(1500,420),'#222');dr=ImageDraw.Draw(proof)
 for j,im in enumerate(ims):
  im.thumbnail((500,395));proof.paste(im,(j*500,0));dr.text((j*500+4,398),fs[j].stem,fill='white')
 panels.append(proof)
if panels:
 out=Image.new('RGB',(1500,420*len(panels)),'#222')
 for i,im in enumerate(panels):out.paste(im,(0,420*i))
 out.save(d/'comparison-1295-private.jpg',quality=94)
(d/'evaluation-1295-public.json').write_text(json.dumps({'rows':rows,'limits':'All images actual rendered comparison. Source color mask restricted to visible towers. No full street scene or final photoreal claim.'},indent=2));print(rows)
