"""Fixed independent whole-photo ROI including actual construction mass and
surrounding sky. Evaluate actual presence rather than geometric overlays.
Manual target rectangle not fit to renderer, no candidate pixels used for
region selection. Walking views evaluated visually, no source claim."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'lot91-1235-actual';q=p/'north-context-mapillary-1214/lot91-1227';rows=[];ims=[]
regions={'holdout--160':(340,285,440,545),'holdout--83':(340,285,445,545),'holdout-121':(355,285,455,545)}
for k,(x0,y0,x1,y1) in regions.items():
 files=[q/(k+'-private.png'),d/(k+'-base-oidn.png'),d/(k+'-lot91-oidn.png')]
 if not all(f.exists() for f in files):continue
 I=[Image.open(f).convert('RGB') for f in files];a=[np.asarray(x,'f4')/255 for x in I];X=np.zeros(a[0].shape[:2],bool);X[y0:y1,x0:x1]=True;M={'targetWithContext':X,'upperCore':X.copy(),'wholeFrame':np.ones_like(X)};M['upperCore'][440:]=False
 row={'case':k,'regions':{}}
 for n,m in M.items():
  err=[float(np.abs(v[m]-a[0][m]).mean()) for v in a[1:]];row['regions'][n]={'pixels':int(m.sum()),'baseMAE':err[0],'candidateMAE':err[1],'relativeImprovementPct':100*(1-err[1]/max(err[0],1e-8))}
 im=Image.new('RGB',(1200,320),'#222');dr=ImageDraw.Draw(im)
 for i,f in enumerate(I):f.thumbnail((400,300));im.paste(f,(i*400,0));dr.text((i*400+3,302),k+' | '+['withheld source','base actual','Lot91 actual'][i],fill='white')
 ims.append(im);rows.append(row)
if ims:
 proof=Image.new('RGB',(1200,320*len(ims)),'#222')
 for i,im in enumerate(ims):proof.paste(im,(0,320*i))
 proof.save(d/'comparison-1235-private.jpg',quality=94)
(d/'evaluation-1235-public.json').write_text(json.dumps({'rows':rows,'limits':'Fixed whole-photo reserve rectangle and upper core, actual same cameras, construction-stage candidate. Existing incomplete reference appearance and nearby low mass remain; no lifelike claim.'},indent=2));print(rows)
