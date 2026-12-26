"""Fixed reserve whole tree region and green interior MAE; compare actual
identical pose and two translated local walks. No holdout color fitting."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-original-foliage-1341');d=p/'actual-1345';r=p/'refs-1345';R=np.asarray(Image.open(r/'held-00-ref.png').convert('RGB'),'f4')/255
rows=[];canvas=Image.new('RGB',(1500,410*3),'#222');dr=ImageDraw.Draw(canvas)
for i,k in enumerate(['held-00','walk-day','walk-translated-day']):
 ims=[Image.open(d/v/(k+'-oidn.png')).convert('RGB') for v in ('base','chroma')];A=[np.asarray(im,'f4')/255 for im in ims];assert A[0].shape==A[1].shape
 row={'case':k,'actual':True,'walkingEye':i>0}
 if i==0:
  for m in ('tree-region','green-interior'):
   mask=np.asarray(Image.open(r/('held-00-'+m+'.png')).convert('L'))>0;assert mask.shape==R.shape[:2] and mask.sum()>100
   a,b=[float(abs(v[mask]-R[mask]).mean()) for v in A]
   row[m]={'pixels':int(mask.sum()),'baseMAE':a,'candidateMAE':b,'relativeImprovementPct':100*(1-b/max(a,1e-8))}
  ims=[Image.fromarray(np.uint8(R*255+.5))]+ims;labels=['independent reference','prior physical','day chromatic proxy']
 else:
  row['meanRGBChange']=float(abs(A[0]-A[1]).mean());labels=['prior physical','day chromatic proxy']
 for j,im in enumerate(ims):
  im.thumbnail((500,375));canvas.paste(im,(j*500,i*410));dr.text((j*500+3,i*410+378),k+' '+labels[j],fill='white')
 rows.append(row);print(row,flush=True)
canvas.save(d/'comparison-1345-private.jpg',quality=94);(d/'evaluation-1345-public.json').write_text(json.dumps({'rows':rows,'limits':'One independent actual registered tree-rich appearance reserve, two unmatched local eye-height views. No coverage improvement or measured geometry claim from a color change.'},indent=2))
