"""Cross-check 2026 street-derived roof of object 25 against the existing
walkway cameras. Street-only fit frozen. Do not change it from the reserve.
Compare fixed geometry occupancy, not rendered quality."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0].replace('height-trial.in','street1218.in').replace('height-trial.out','street1218.out'),'1200 shared training/raster','exec'))
r=json.load(open(p/'north-context-mapillary-1214/roof-1217-private.json'));h,dx,dz,scale=r['fit'];i=25;q=D[i];V=np.array(q['V']);cent=np.array([[530.87,-1393.27],[548.49,-1358.80],[607.75,-1388.86]]).mean(0);v=V.copy();v[:,[0,2]]=(V[:,[0,2]]-cent)*scale+cent+[dx,dz];v[V[:,1]>0,1]=h;c={'object':q['object'],'V':v.tolist(),'F':q['F'],'method':'Fixed street-side roof height/footprint fit from new 2026 provider photographs'}
A=raster(current,Q);B=raster({**current,i:c},Q);rows=score(B,A,i,Q);proof=Image.new('RGB',(1500,350*3),'#222');dr=ImageDraw.Draw(proof);j=0
for q in Q:
 k=q['name'];sky,building=maps[k];prev=A[k];now=B[k];M=(prev==i)|(now==i)
 if q['role']=='holdout':
  im=np.array(Image.open(base/(k+'-private.png')).convert('RGB'))
  for n,ii in enumerate([None,prev,now]):
   x=im.copy()
   if ii is not None:
    m=sky&(ii>=0)&M;x[m]=np.uint8(.25*x[m]+.75*np.array([255,30,60]));lost=building&(ii<0)&M;x[lost]=np.uint8(.25*x[lost]+.75*np.array([20,220,240]))
   pic=Image.fromarray(x);pic.thumbnail((500,330));proof.paste(pic,(n*500,j*350));dr.text((n*500+3,j*350+330),k+' | '+['source','prior','street roof candidate'][n],fill='white')
  j+=1
(d/'street-roof-1218-private.json').write_text(json.dumps({'25':c}));(d/'street-roof-1218-public.json').write_text(json.dumps({'geometryCandidate':i,'source':'Frozen independent 2026 street-derived roof candidate, 1217; no walkway-photo fit.','comparisons':rows,'limits':'Raster occupancy geometry only; red false sky, cyan uncovered building, actual render and accuracy not yet established.'},indent=2));proof.save(d/'street-roof-1218-proof-private.jpg',quality=93);print(rows)
