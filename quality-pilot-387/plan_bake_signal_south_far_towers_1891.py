"""Build depth-separated distant scenic silhouettes anchored to triangulated roof landmarks.
Rectify physically shaded front-face texture from corroborating training photos, excluding sky/water.
Unknown rear massing and interpolated profiles explicitly inferred; no city-side traversal."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json,warnings
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-south-far-source-1885';O=J/'signal-south-far-towers-1891';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-south-far-roof-fit-1887/south-far-roof-fit-public.json'));P={k:np.array(v)for k,v in fit['pointsXYZ'].items()};cams={q['row']:q for q in json.load(open(A/'south-far-cameras-public.json'))['views']};train=[73,79,83,88,59,67];row=79
ims={i:np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),np.float32)/255 for i in train}
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def ray(i,xy):
 C,f,r,u,q=frame(i);d=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];return C,d/np.linalg.norm(d)
def proj(i,X):
 C,f,r,u,q=frame(i);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1),z
# Source row79 visible outline approximations. Bottom vertices are clipped to physically based city datum.
specs=[
 ('blue-flat',('blueFlatLeft','blueFlatRight'),[(111,243),(147,243),(148,382),(111,382)],.62),
 ('slim-tan',('slimTanTop',),[(351,298),(355,294),(362,294),(362,289),(374,289),(374,299),(387,300),(387,382),(351,382)],.60),
 ('dark-slab',('darkSlabLeft','darkSlabRight'),[(449,293),(455,289),(482,289),(488,293),(489,382),(449,382)],.64),
 ('central-crown',('centralCrownApex',),[(527,300),(534,294),(541,294),(541,287),(552,287),(556,279),(560,286),(569,289),(574,302),(575,384),(527,384)],.60),
 ('green-crown',('greenCrownApex',),[(580,307),(589,301),(598,299),(603,292),(609,294),(610,298),(618,300),(624,312),(624,385),(580,385)],.63),
 ('narrow-crown',('narrowCrownApex',),[(625,321),(631,314),(639,312),(644,306),(647,308),(648,312),(661,316),(669,324),(669,386),(625,386)],.55),
 ('paired-crown',('pairedCrownApex',),[(680,329),(686,322),(694,321),(701,315),(714,315),(717,318),(729,313),(740,317),(744,327),(747,385),(680,385)],.52),
 ('wide-cap',('wideCapApex',),[(758,316),(766,315),(776,307),(783,305),(788,310),(799,312),(809,322),(810,385),(758,385)],.60),
 ('right-tower',('rightTowerLeft','rightTowerRight'),[(963,244),(998,244),(998,285),(1010,286),(1010,365),(963,365)],.65)
]
rec=[];C0=np.array(cams[row]['C'])
for name,anchors,poly,depthfrac in specs:
 pts=[P[k] for k in anchors];p=np.mean(pts,axis=0);roofObs=np.mean([fit['trainingMarks'][k][str(row)] for k in anchors],axis=0);roofProj=proj(row,p)[0];delta=roofProj-roofObs
 # For paired flat endpoints, use actual known horizontal width orientation, otherwise face median shore camera.
 normal=C0[[0,2]]-p[[0,2]];normal/=np.linalg.norm(normal)
 if len(pts)==2:
  t=(pts[1][[0,2]]-pts[0][[0,2]]);t/=np.linalg.norm(t);nn=np.array([-t[1],t[0]]);normal=nn if nn@normal>0 else -nn
 else:
  t=np.array([-normal[1],normal[0]])
  # Orient t toward source image right.
  if proj(row,np.array([p[0]+t[0],p[1],p[2]+t[1]]))[0][0]<roofProj[0]:t=-t
 normal=np.array([-t[1],t[0]]) if np.array([-t[1],t[0]])@normal>0 else np.array([t[1],-t[0]])
 uv=[]
 for i,(x,y) in enumerate(poly):
  C,d=ray(row,np.array([x,y])+delta);lam=(p[[0,2]]-C[[0,2]])@normal/(d[[0,2]]@normal);q=C+d*lam;u=(q[[0,2]]-p[[0,2]])@t
  yy=-3.31 if i>=len(poly)-2 else q[1];uv.append([float(u),float(yy)])
 uv=np.array(uv);umin,umax=uv[:,0].min(),uv[:,0].max();ymin,ymax=-3.31,uv[:,1].max();width=umax-umin;height=ymax-ymin
 if width<6 or width>180 or height<30 or height>260:print('reject',name,width,height);continue
 # Front silhouette polygon includes true depth-varying roof mass; create an atlas at native useful detail.
 W=int(np.clip(round(width/np.linalg.norm(p-C0)*1300*2.1),64,256));H=int(np.clip(round(W*height/width),96,320))
 U,Y=np.meshgrid(umin+(np.arange(W)+.5)/W*width,ymax-(np.arange(H)+.5)/H*height);X=np.stack([p[0]+t[0]*U,Y,p[2]+t[1]*U],-1)
 mask=Image.new('L',(W,H));ImageDraw.Draw(mask).polygon([((u-umin)/width*W,(ymax-y)/height*H)for u,y in uv],fill=255);shape=np.asarray(mask)>0
 raw=[];valid=[]
 for i in train:
  im=ims[i];xy,z=proj(i,X);xx,yy=xy.transpose(2,0,1);cols=np.stack([map_coordinates(im[:,:,k],(yy,xx),order=1,mode='nearest')for k in range(3)],-1);lum=cols.mean(2);sat=cols.max(2)-cols.min(2)
  # Sky in these sources is rosy/pale; require static-looking lower-luminance, low saturation surface.
  ok=shape&(z>200)&(xx>=1)&(xx<im.shape[1]-2)&(yy>=145)&(yy<403)&(lum<.77)&(lum>.19)&(sat<.26)&(Y>0)
  # Exclude yellow foreground lamps, high-saturation vehicles, frame edge.
  ok&=~((cols[...,0]>.66)&(cols[...,1]>.60)&(cols[...,2]<.38))
  raw.append(cols);valid.append(ok)
 raw=np.asarray(raw);valid=np.asarray(valid)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0)
 med=np.nan_to_num(med);agree=valid&(np.max(abs(raw-med[None]),axis=-1)<.095);support=shape&(agree.sum(0)>=3)
 if support.sum()<50:print('insufficient',name,support.sum());continue
 base=np.median(med[support],axis=0);alpha=np.clip(gaussian_filter(binary_erosion(support,iterations=1).astype(float),.65),0,.97)
 # Fixed native appearance variation, lifted gently for physically shaded distant albedo.
 color=np.clip(med*1.06,0,1);Image.fromarray(np.uint8(np.round(np.concatenate([color,alpha[...,None]],axis=2)*255)),'RGBA').save(O/f'{name}-front-private.png')
 rec.append({'name':name,'roofAnchorXYZ':p.tolist(),'anchorNames':list(anchors),'frontCenterXZ':p[[0,2]].tolist(),'alongXZ':t.tolist(),'facingXZ':normal.tolist(),'frontPolygonUY':uv.tolist(),'widthM':width,'heightM':height,'depthM':float(np.clip(width*depthfrac,12,70)),'sourceMedianRGB':base.tolist(),'atlasWH':[W,H],'supportedTexels':int(support.sum()),'shapeTexels':int(shape.sum()),'uvBounds':[float(umin),float(umax),float(ymin),float(ymax)],'roofProjectionOffsetPx':delta.tolist()})
 print(name,'width',round(width,1),'height',round(height,1),'support',support.sum(),flush=True)
(O/'south-far-tower-plan-public.json').write_text(json.dumps({'limits':'Training reference silhouette profiles anchored to triangulated roof landmarks. Distant front planes and unseen thickness/side/back inferred; albedo-like photo-derived texture with ≥3 agreeing sources, no emission and no reserve colors. Nonwalkable scenic context only.','trainingRows':train,'referenceRow':row,'records':rec},indent=2))
