"""Fit the Bund Center crown's circular outer silhouette from native
training photos; reserve two extra training cameras and independent full
panorama holdouts for later render. Official 190ft diameter and 37ft height
are weak metric priors, not direct measured mesh. Crown petals vary in angle."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/bund-center-871');M={q['key']:q for q in json.load(open(p/'manifest-private.json'))}
# Boundary x extrema and highest crown edge y measured from 768 crops.
# 100/130 glowing state excluded from accurate edge fit due bloom.
marks={}
for k in [160,175,183,199,220,245,275]:
 a=np.asarray(Image.open(p/f"crown-{k}.jpg").convert("RGB")).astype(float);yy,xx=np.where(a[330:395,280:490].mean(2)<175);marks[k]=(int(xx.min()+280),int(xx.max()+280),int(yy.min()+330))
train=[160,175,183,199,245];valid=[220,275]
angles=np.linspace(0,2*np.pi,360,endpoint=False)
def project(k,P):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T
 return v[:,:2]/v[:,2:]*q['focalPx']+np.array(q['imageSize'])/2
def pred(k,x):
 cx,cz,R,drop,ytop=x; yedge=ytop-drop
 # outer tips widen and curl lower; high loops at 0.84 radius.
 ring=np.c_[cx+R*np.cos(angles),np.full(len(angles),yedge),cz+R*np.sin(angles)]
 tops=np.c_[cx+.84*R*np.cos(angles),np.full(len(angles),ytop),cz+.84*R*np.sin(angles)]
 a=project(k,ring);b=project(k,tops);return np.array([a[:,0].min(),a[:,0].max(),b[:,1].min()])
def residual(x):
 return np.r_[np.concatenate([(pred(k,x)-marks[k]) for k in train]),(x[2]-28.956)/2,(x[4]-194.6)/2,(x[3]-3.5)/2]
x=least_squares(residual,[-290,573,29,3.5,194.6],bounds=([-320,505,20,0,185],[-240,600,37,8,205]),loss='soft_l1',f_scale=2,max_nfev=150).x
err={str(k):{'predPx':pred(k,x).tolist(),'referencePx':list(obs),'meanAbsBoundaryPx':float(np.abs(pred(k,x)-obs).mean())} for k,obs in marks.items()}
old=[-289.77,572.71,28.956,3.5,195.5]
rep={'centerXZ':x[:2].tolist(),'outerRadiusM':float(x[2]),'outerTipHeightM':float(x[4]-x[3]),'highestPetalHeightM':float(x[4]),'publishedCrownDiameterM':57.912,'publishedCrownHeightM':11.2776,'publishedSource':'https://www.hospitalitynet.org/news/4010399','officialIdentity':'https://www.bundcenter.com/en/about_bci/','trainingCameras':train,'reservedTrainingCameras':valid,'trainingMedianBoundaryPx':float(np.median([err[str(k)]['meanAbsBoundaryPx'] for k in train])),'reservedMeanBoundaryPx':float(np.mean([err[str(k)]['meanAbsBoundaryPx'] for k in valid])),'oldMappedCenterXZ':old[:2],'oldPriorReservedMeanBoundaryPx':float(np.mean([np.abs(pred(k,old)-marks[k]).mean() for k in valid])),'errors':err,'limits':'Thresholded native dark crown extremal boundaries in predeclared source crop (no saturated bloom fit), circular outer envelope approximates individual petal silhouette. Geometry design prior and separate holdout needed. Center of old rectangular mass is not a verified roof center.'}
(p/'fit-872-public.json').write_text(json.dumps(rep,indent=2));print(rep)
grid=Image.new('RGB',(1500,900),'black');g=ImageDraw.Draw(grid)
for i,k in enumerate(marks):
 im=Image.open(p/f'crown-{k}.jpg');dd=ImageDraw.Draw(im);a=pred(k,x);b=pred(k,old);q=marks[k]
 for zz,c,w in [(q,'white',2),(a,'lime',2),(b,'red',2)]:
  dd.line((zz[0],340,zz[0],405),fill=c,width=w);dd.line((zz[1],340,zz[1],405),fill=c,width=w);dd.line((zz[0],zz[2],zz[1],zz[2]),fill=c,width=w)
 im=im.crop((250,300,520,450)).resize((500,277));cx=i%3*500;cy=i//3*300;grid.paste(im,(cx,cy+20));g.text((cx+5,cy+3),f'{k}m '+('reserved training' if k in valid else 'fit training')+' white observed / lime fit / red prior',fill='white')
grid.save(p/'fit-872-proof-private.jpg',quality=94)
