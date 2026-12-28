"""Independent actual calibrated direct landward facade views, fixed source
plane ROI (no candidate mask tuning). Compare current CP995, geometric
trial and native texture if available."""
from pathlib import Path
import numpy as np,cv2,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];G=np.load(R/'northern-striped-annex-native-atlas-plane-private.npz');center,U=G['centerXZ'],G['uDirection'];views={}
for i in (52,53):
 src=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-reserve{i}-private.jpg'))[...,::-1],(750,562),interpolation=cv2.INTER_AREA).astype(np.float32)/255;H,W=src.shape[:2]
 def polygon(u0,u1,y0,y1):
  P=[]
  for u,y in [(u0,y0),(u1,y0),(u1,y1),(u0,y1)]:
   xz=center+U*u;P.append([xz[0],y,xz[1]])
  d=(np.array(P)-C[i])@A.T;uv=d[:,:2]/d[:,2,None]*K[0,0]+K[:2,2];uv*=np.array([W/1500,H/1125]);m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.rint(uv).astype(np.int32)],1);return m>0
 facade=polygon(float(G['u0']),float(G['u1']),-2.9,4.25);upper=polygon(float(G['u0']),float(G['u1']),-.8,4.25);win=polygon(.35,1.83,-1.35,1.80)
 masks={'facadeRegion':facade,'upperFacade':upper,'rightWindow':win}
 for k,m in masks.items():cv2.imwrite(str(R/f'northern-striped-annex-reserve{i}-{k}-fixed-mask-private.png'),m.astype('uint8')*255)
 rep={'eligiblePixels':{k:int(m.sum())for k,m in masks.items()}}
 for var in ('candidate','annex-geometry','annex-native'):
  f=R/f'northern-lawn-landward-reserve{i}-{var}-render-private.png'
  if not f.exists():continue
  a=cv2.imread(str(f))[...,::-1].astype(np.float32)/255;assert a.shape==src.shape;rep[var]={k:float(np.abs(a[m]-src[m]).mean())for k,m in masks.items()}
  if var!='candidate':rep[var+'ReductionPercent']={k:100*(1-rep[var][k]/rep['candidate'][k])for k in masks}
 views[str(i)]=rep;print(i,rep)
(R/'northern-striped-annex-reserve-public.json').write_text(json.dumps({'limits':'Actual two wholly withheld direct landward images; fixed source-plane region masks and shape-specific window crop, static appearance only.', 'views':views},indent=2))
