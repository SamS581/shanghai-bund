"""Native training-only white building facade radiance. Use near-normal
camera 15 for the clear actual masonry and illuminated lobby, supplement
missing regions only where another two views agree; no moving street traffic."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/white-facade-front-707');m=json.load(open(p/'window-axes-708-private.json'));b=json.load(open(p/'outline-709-private.json'));C=np.array(m['centerXZ']);a=np.deg2rad(m['orientationEastDeg']);N=np.array([np.sin(a),-np.cos(a)])
M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};obs={int(k):v for k,v in m['observations'].items()};axes=np.array(m['windowAxesAlongM']);P0=np.array(m['worldM'])
n0,n1=b['alongRangeM'];y0,y1=-3.4,19.4;W,H=960,920;xx,yy=np.meshgrid(np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5);XZ=C+N*xx[...,None];P=np.stack([XZ[...,0],yy,XZ[...,1]],-1)
# Training silhouette masks and visible static front, manually exclude street
# bus, lamp glow and branch occlusions. Roof balustrade gaps are geometry.
polys={
 15:np.array([(596,693),(618,678),(878,672),(887,693),(893,828),(862,838),(850,865),(810,850),(800,950),(771,974),(700,974),(690,950),(678,962),(641,949),(623,938),(611,870),(605,828)],'i4'),
 40:np.array([(590,683),(600,670),(875,689),(880,812),(872,861),(849,852),(832,848),(804,869),(784,848),(750,845),(719,852),(702,841),(655,854),(610,831),(595,820)],'i4'),
 60:np.array([(594,678),(601,669),(854,697),(855,844),(838,856),(824,847),(801,831),(775,850),(744,831),(714,843),(682,831),(650,827),(615,821),(595,803)],'i4'),
 -10:np.array([(620,698),(633,687),(856,673),(864,705),(865,812),(835,819),(815,807),(788,813),(759,795),(729,811),(700,804),(666,808),(625,793)],'i4')
}
def project(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return(v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
A=[];V=[]
for k,poly in polys.items():
 im=np.asarray(Image.open(p/f'view-{k}.jpg').convert('RGB'),dtype='f4')/255;mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[poly],255);uv=project(P,k);res=np.array(obs[k])-project(P0,k);u=np.stack([np.interp(xx,axes,res[:,0,j]) for j in (0,1)],-1);l=np.stack([np.interp(xx,axes,res[:,1,j]) for j in (0,1)],-1);t=np.clip((yy-m['lowerWindowCenterY'])/(m['upperWindowCenterY']-m['lowerWindowCenterY']),0,1)[...,None];uv+=np.clip(u*t+l*(1-t),-6,6);rgb=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_CUBIC)
 ok=cv2.remap(mask,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
 # Keep genuine warm illuminated entrance; avoid obvious upper sky and
 # unwanted front vegetation projecting over actual masonry.
 ok&=~((yy>17.5)&(rgb[...,0]>.8)&(rgb[...,1]>.7)&(rgb[...,2]>.6))
 A.append(rgb);V.append(ok)
A=np.stack(A);V=np.stack(V);low=np.stack([cv2.GaussianBlur(v,(0,0),2) for v in A]);agree=(np.mean(abs(low-low[0:1]),axis=-1)<.17)&V;confirm=V[0]&(agree.sum(0)>=2);valid=V[0].copy();rgb=A[0].copy()
for i in range(1,len(A)):
 agree=(np.mean(abs(low-low[i:i+1]),axis=-1)<.15)&V;add=(~valid)&V[i]&(agree.sum(0)>=2);rgb=np.where(add[...,None],A[i],rgb);valid|=add
alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/4,0,1)
Image.fromarray((np.clip(np.concatenate([rgb,alpha[...,None]],-1),0,1)*255).astype('u1'),'RGBA').save(p/'front-native-710-rgba.png')
rep={'centerXZ':C.tolist(),'eastNormalAngleDeg':m['orientationEastDeg'],'alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'actualSourceTexels':int(valid.sum()),'corroboratedTexels':int(confirm.sum()),'corroboratedAreaM2':float(confirm.mean()*(n1-n0)*(y1-y0)),'primaryCamera':15,'limits':'Native clear near-normal upper facade and central glowing entrance. Geometry of actual window/entry openings and roof coping separate. Unobserved areas remain absent.'};(p/'front-native-710-private.json').write_text(json.dumps(rep,indent=2));print(rep)
