"""Fair comparison of separately rendered source-native and calibrated
palette material variants over the same union of physical face ROIs in two
complete reserved photos. Does not fit candidate materials."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()};A=json.load(open(R/'northern-proxy-native-uv-atlas-private.json'))['faces'];B=json.load(open(R/'northern-proxy-source-palette-fit-private.json'))['faces'];M={**A,**B};out=[]
for i in (44,88):
 q=cs[i];assert q['part']=='reserve';src=np.asarray(Image.open(R/f"{q['prefix']}-reserve{i}-private.jpg").convert('RGB').resize((900,360))).astype(float)/255;ims={}
 for tag,prefix in [('prior','northern-proxy-facade'),('native','northern-proxy-native-uv'),('palette','northern-proxy-palette')]:
  role='prior'if tag=='prior'else 'candidate';ims[tag]=np.asarray(Image.open(R/f'{prefix}-{i}-{role}-actual-private.png').convert('RGB')).astype(float)/255
 roi=Image.new('L',(900,360));draw=ImageDraw.Draw(roi)
 for f in M.values():
  vs=np.asarray(f['vertices'])[:,[0,2,1]]*[1,1,-1];vv=(vs-C[i])@np.array(q['cameraFrame']).T
  if np.any(vv[:,2]<2):continue
  uv=(np.asarray(q['principal'])+q['focalPx']*vv[:,:2]/vv[:,2,None])*.6;draw.polygon([tuple(v)for v in uv],fill=255)
 M0=np.asarray(roi)>0;yy,xx=np.meshgrid(np.arange(360)+.5,np.arange(900)+.5,indexing='ij');raw=M0&(yy>85)&(yy<200)&(src.mean(-1)>.13)&(src.mean(-1)<.83)&~((src[...,0]>.64)&(src[...,0]-src[...,2]>.13));u=xx/.6+off[i][0];v=yy/.6+off[i][1];dd=corr[i];w=(dd['xMagnolia']-u)/(dd['xMagnolia']-dd['xClock']);u+=w*dd['relativeDx'];v+=w*dd['relativeDy'];u=.6*u-.5;v=.6*v-.5;shift=np.stack([map_coordinates(src[:,:,k],[v,u],order=1,mode='nearest')for k in range(3)],-1);mask=M0&(yy>85)&(yy<200)&(shift.mean(-1)>.13)&(shift.mean(-1)<.83)&~((shift[...,0]>.64)&(shift[...,0]-shift[...,2]>.13))
 r={'row':i,'pixels':int(mask.sum())}
 for tag,im in ims.items():r[tag]=dict(raw=float(np.mean(abs(im[raw]-src[raw]))),corrected=float(np.mean(abs(im[mask]-shift[mask]))))
 out.append(r);print(r,flush=True)
(R/'northern-proxy-material-variant-union-metrics-private.json').write_text(json.dumps(dict(metrics=out,nativeFaces=len(A),paletteFaces=len(B),overlapFaces=len(set(A)&set(B)),unionFaces=len(M)),indent=2))
