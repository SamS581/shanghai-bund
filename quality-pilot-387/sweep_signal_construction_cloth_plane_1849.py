"""Source-only front scaffold cloth plane sweep around independently measured roof-edge direction.
Weak-texture source, score band-seam high-pass agreement across training views; reserve not fit.
"""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-podium-support-1841';O=J/'signal-adjacent-cloth-plane-1849';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-adjacent-construction-fit-1847/construction-roof-fit-public.json'));a=np.array(fit['pointsXYZ']['roofLeft'])[[0,2]];b=np.array(fit['pointsXYZ']['roofRight'])[[0,2]];e0=(b-a)/np.linalg.norm(b-a);n0=np.array([-e0[1],e0[0]])
cams={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']};train=[59,63,67,73,77,81];reserve=[62,69,70]
# Source-only manual cloth visibility masks (gray front only, not beige roof).
polys={
59:[(596,293),(628,265),(913,211),(930,420),(918,615),(604,615)],
63:[(624,263),(665,226),(1035,153),(1070,610),(1065,650),(618,642)],
67:[(686,234),(716,202),(1099,135),(1099,725),(710,708)],
73:[(811,211),(1099,187),(1099,680),(780,730)],
77:[(872,232),(1099,226),(1099,700),(820,690)],
81:[(880,261),(1099,285),(1099,720),(865,680)]
}
ims={};masks={};hi={};lum={}
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),np.float32)/255;ims[i]=im;v=im@np.array([.2126,.7152,.0722],np.float32);h=v-gaussian_filter(v,2.5)
 # Smooth minor sensor noise while keeping horizontal seams and fixed white patches.
 hi[i]=gaussian_filter(h,.6).astype(np.float32);lum[i]=v.astype(np.float32);m=np.zeros(v.shape,np.uint8);cv2.fillPoly(m,[np.array(polys[i],np.int32)],255)
 rr,gg,bb=im.transpose(2,0,1);good=(bb>rr-.035)&(gg>rr-.035)&(v>.25)&(v<.80)&((im.max(2)-im.min(2))<.22)
 m[~good]=0;masks[i]=cv2.erode(m,np.ones((5,5),np.uint8))
def proj(row,P):
 q=cams[row];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=P-C;z=d@f;xx=(q['W']-1)/2+q['F']*(d@r)/z;yy=(q['H']-1)/2-q['F']*(d@u)/z;return xx.astype(np.float32),yy.astype(np.float32)
X,Y=np.meshgrid(np.linspace(-2,23,240),np.linspace(10,27,136))
def evaluate(off,ang):
 t=np.deg2rad(ang);e=np.array([np.cos(t)*e0[0]-np.sin(t)*e0[1],np.sin(t)*e0[0]+np.cos(t)*e0[1]]);anchor=a+n0*off;P=np.stack([anchor[0]+e[0]*X,Y,anchor[1]+e[1]*X],-1);allh=[];allv=[];valid=[]
 for i in train:
  x,y=proj(i,P);allh.append(cv2.remap(hi[i],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT));allv.append(cv2.remap(lum[i],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT));valid.append(cv2.remap(masks[i],x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>127)
 pairs=[]
 for j,i in enumerate(train):
  for k,l in enumerate(train[j+1:],j+1):
   if np.linalg.norm(np.array(cams[i]['C'])[[0,2]]-np.array(cams[l]['C'])[[0,2]])<8:continue
   m=valid[j]&valid[k]
   if m.sum()<650:continue
   x=allh[j][m];y=allh[k][m]
   # Standardization handles different source contrast; genuine texture peaks must agree.
   s=np.corrcoef(x,y)[0,1]if x.std()>.002 and y.std()>.002 else 0
   v1=allv[j][m];v2=allv[k][m];bias=np.median(v1-v2);mad=float(np.median(abs(v1-v2-bias)))
   pairs.append({'rows':[i,l],'count':int(m.sum()),'highpassNCC':float(s),'medianColorMAD':mad})
 if not pairs:return {'offsetM':off,'angleDeg':ang,'score':-99,'pairs':[]}
 w=np.array([np.sqrt(p['count'])for p in pairs]);score=float(np.average([p['highpassNCC']-.8*p['medianColorMAD']for p in pairs],weights=w))
 return {'offsetM':float(off),'angleDeg':float(ang),'score':score,'pairs':pairs}
coarse=[]
for off in np.arange(2.5,8.6,.75):
 for ang in [-7,-5,-3,-1,1,3,5,7]:coarse.append(evaluate(off,ang))
best=max(coarse,key=lambda q:q['score']);print('coarse',best['offsetM'],best['angleDeg'],best['score'],flush=True)
refined=[evaluate(off,ang)for off in np.arange(best['offsetM']-.75,best['offsetM']+.751,.25)for ang in np.arange(best['angleDeg']-2,best['angleDeg']+2.01,1)]
chosen=max(refined,key=lambda q:q['score'])
t=np.deg2rad(chosen['angleDeg']);e=np.array([np.cos(t)*e0[0]-np.sin(t)*e0[1],np.sin(t)*e0[0]+np.cos(t)*e0[1]]);n=np.array([-e[1],e[0]]);anchor=a+n0*chosen['offsetM']
# compare independently visible right edge approximate location to candidate plane, as sanity only.
right=np.array(fit['pointsXYZ']['clothRightVisible'])[[0,2]]
report={'limits':'Weak-texture cloth plane sweep on six training views with manual visibility masks. Unknown pose error and seam repetition; not measured surveyed geometry. Reserve photos not used in fit. Higher NCC means stronger fixed pattern agreement; compare coarse maxima and pair support before selection.','trainingRows':train,'reserveRows':reserve,'coarse':coarse,'refined':refined,'selected':chosen,'normalXZ':n.tolist(),'tangentXZ':e.tolist(),'anchorXZ':anchor.tolist(),'c':float(anchor@n),'clothRightApproxPlaneResidualM':float((right-anchor)@n),'clothRightApproxAlongM':float((right-anchor)@e)}
(O/'cloth-plane-sweep-public.json').write_text(json.dumps(report,indent=2));print('selected',chosen,'normal',n,'c',anchor@n,'right residual', (right-anchor)@n,flush=True)
