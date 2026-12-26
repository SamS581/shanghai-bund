"""Compare candidate physical seamless material to both previous base and
direct atlas patch at same source camera. Separately evaluate approximate
sign ROI from predeclared training-fit physical quad and reserve controls.
Full outside-route background not modeled; no claim full image realism."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'aia-seamless-1315-actual';b=p/'aia-day-1312-actual';r=p/'north-context-mapillary-1214/aia-day-1294/day-actual-ref-1312';Q=json.load(open(r/'view-private.json'));S=json.load(open(r.parent/'roof-sign-1313-private.json'));q=np.array(S['worldCornersM']);z=(q-Q['cameraWorldM'])@np.array(Q['R']).T;uv=z[:,:2]/z[:,2,None]*Q['F']+[512,384];signM=np.zeros((768,1024),'u1');cv2.fillConvexPoly(signM,np.rint(uv).astype('i4'),1);signM=cv2.dilate(signM,np.ones((9,9),'u1'))>0
M=np.array(Image.open(r/'AIA-visible-mask.png'))>0;fs=[r/'ref-undistorted.png',b/'source-holdout-base-oidn.png',b/'source-holdout-nativeDay-oidn.png',d/'source-holdout-seamless-oidn.png',d/'source-holdout-sign-oidn.png'];ims=[Image.open(f).convert('RGB')for f in fs];A=[np.asarray(im,'f4')/255 for im in ims];names=['prior','directPatch','seamless','seamlessSign'];rows={n:{'facadeMAE':float(abs(a[M]-A[0][M]).mean()),'fixedSignRegionMAE':float(abs(a[signM]-A[0][signM]).mean())} for n,a in zip(names,A[1:])}
proof=Image.new('RGB',(1250,800),'#222');dr=ImageDraw.Draw(proof)
for i,im in enumerate(ims):
 c=im.crop((280,5,440,210)).resize((240,308));proof.paste(c,(i*250,0));dr.text((i*250+3,310),['reserve crop','prior','direct patch','seamless','seamless + sign'][i],fill='white')
for i,f in enumerate([b/'walk-day-nativeDay-oidn.png',d/'walk-day-sign-oidn.png']):
 if f.exists():
  im=Image.open(f);im.thumbnail((625,455));proof.paste(im,(i*625,340));dr.text((i*625+3,750),['prior direct patch walking','new seamless + sign walking'][i],fill='white')
proof.save(d/'comparison-1315-private.jpg',quality=94);(d/'evaluation-1315-public.json').write_text(json.dumps({'regions':{'facadePixels':int(M.sum()),'signPixels':int(signM.sum())},'rows':rows,'limits':'Actual same registered source camera; whole-photo reserve color not used. Sign region approximated from two training source geometry controls. Alternative physical material evaluated separately; unmatched walking view visual only.'},indent=2));print(rows)
