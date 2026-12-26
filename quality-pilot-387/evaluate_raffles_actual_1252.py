"""Actual same-camera Raffles twin tower addition, previous Lot91
candidate remains present. Fixed whole-photo reserve union bounding
region from mapped/observed east/west roof positions, no target fitting."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-wide-1252-actual';q=p/'north-context-mapillary-1214/lot91-1227';base=p/'lot91-1235-actual';rows=[];ims=[]
regions={'holdout--160':(605,350,755,545),'holdout--83':(605,345,755,545),'holdout-121':(615,340,765,545)}
for k,(x0,y0,x1,y1) in regions.items():
 files=[q/(k+'-private.png'),base/(k+'-lot91-oidn.png'),d/(k+'-raffles-oidn.png')]
 if not all(f.exists() for f in files):continue
 I=[Image.open(f).convert('RGB') for f in files];a=[np.asarray(x,'f4')/255 for x in I];X=np.zeros(a[0].shape[:2],bool);X[y0:y1,x0:x1]=True;M={'twinTowerRegion':X,'upperTowers':X.copy(),'wholeFrame':np.ones_like(X)};M['upperTowers'][470:]=False
 row={'case':k,'regions':{}}
 for n,m in M.items():
  err=[float(np.abs(v[m]-a[0][m]).mean()) for v in a[1:]];row['regions'][n]={'pixels':int(m.sum()),'baseMAE':err[0],'candidateMAE':err[1],'relativeImprovementPct':100*(1-err[1]/max(err[0],1e-8))}
 im=Image.new('RGB',(1200,320),'#222');dr=ImageDraw.Draw(im)
 for i,f in enumerate(I):f.thumbnail((400,300));im.paste(f,(i*400,0));dr.text((i*400+3,302),k+' | '+['withheld source','Lot91 actual prior','Raffles added actual'][i],fill='white')
 ims.append(im);rows.append(row)
if ims:
 proof=Image.new('RGB',(1200,320*len(ims)),'#222')
 for i,im in enumerate(ims):proof.paste(im,(0,320*i))
 proof.save(d/'comparison-1252-private.jpg',quality=94)
(d/'evaluation-1252-public.json').write_text(json.dumps({'rows':rows,'limits':'Fixed whole-photo reserve region, actual same-camera addition of known Raffles towers. Source dusk surface support and modeled windows, no final lifelike claim.'},indent=2));print(rows)
