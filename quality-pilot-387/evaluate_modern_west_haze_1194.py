"""Independent actual modern night images. Frozen sky-only rectangles
selected from source reference; no pixel fitting or exposure alignment."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/modern-west-night-1187/actual');rows=[]
# Coordinates normalized in source undistorted sensor image, clear sky and
# deliberately avoid the tower/flag silhouettes and atmospheric bloom.
roi={'west-00':[(.06,.025,.45,.18),(.50,.02,.66,.15),(.88,.02,.97,.21)],'west-01':[(.06,.025,.38,.14),(.40,.03,.56,.13),(.90,.03,.97,.22)]}
panels=[]
for k,rects in roi.items():
 paths=[p/(k+'-ref-undistorted.png'),p/'projected'/(k+'-oidn.png'),p/'haze'/(k+'-oidn.png')]
 if not all(x.exists() for x in paths):continue
 ims=[Image.open(x).convert('RGB') for x in paths];W,H=ims[0].size
 m=Image.new('L',(W,H));dr=ImageDraw.Draw(m)
 for x0,y0,x1,y1 in rects:dr.rectangle((round(x0*W),round(y0*H),round(x1*W),round(y1*H)),fill=255)
 M=np.asarray(m)>0;a=[np.asarray(x,'f4')/255 for x in ims];base=float(np.abs(a[1][M]-a[0][M]).mean());new=float(np.abs(a[2][M]-a[0][M]).mean());rows.append({'case':k,'fixedSkyPixels':int(M.sum()),'referenceMedianRGB':np.median(a[0][M],0).tolist(),'priorMedianRGB':np.median(a[1][M],0).tolist(),'candidateMedianRGB':np.median(a[2][M],0).tolist(),'priorMAE':base,'candidateMAE':new,'relativeImprovementPct':100*(1-new/max(base,1e-8)),'outsideSkyROIChangeMeanAbs':float(np.abs(a[2][~M]-a[1][~M]).mean())})
 proof=Image.new('RGB',(W*3,H+23),'#222');dr=ImageDraw.Draw(proof)
 for j,(im,label) in enumerate(zip(ims,('Independent 2026 photo','Prior actual','World-fixed modern haze actual'))):proof.paste(im,(j*W,0));dr.text((j*W+4,H+4),k+' | '+label,fill='white')
 panels.append(proof);m.save(p/(k+'-sky-1194-mask.png'))
if panels:
 proof=Image.new('RGB',(max(i.width for i in panels),sum(i.height for i in panels)));y=0
 for i in panels:proof.paste(i,(0,y));y+=i.height
 proof.save(p/'comparison-haze-1194-private.jpg',quality=94)
(p/'evaluation-haze-1194-public.json').write_text(json.dumps({'rows':rows,'limits':'Independent reference sky appearance on fixed unobstructed rectangles. Original diffuse and reflective world retained. No absolute radiance or contemporaneous exposure match claim.'},indent=2));print(rows)
