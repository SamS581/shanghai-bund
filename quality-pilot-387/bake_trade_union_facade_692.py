"""Prepare the actual Art Deco Trade Union front facade texture for the next
physical building reconstruction. Native training sources only. Measured
six-window plane; bounded stone area and actual observed outline separate."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/trade-union-front-689');r=json.load(open(p/'window-axes-690-private.json'));m=next(q for q in json.load(open('release382/Full-scene/scene-manifest.json'))['historicTimeFacades']['rows'] if q['id']=='178405872');a=np.deg2rad(r['orientationEastDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);C=np.array(m['frontXZ'])+E*r['normalOffsetM'];M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};obs={int(k):v for k,v in r['observations'].items()};axes=np.array(r['windowAxesAlongM']);P0=np.array(r['worldM'])
# Bounds encompass the actual visible front and stepped roof; outside
# training-photograph masks stays transparent. No artificial sky texture.
n0,n1=-8.7,18.3;y0,y1=1.,30.2;W,H=850,900;xx,yy=np.meshgrid(np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5);XZ=C+N*xx[...,None];P=np.stack([XZ[...,0],yy,XZ[...,1]],-1)
# Native masks of actual static front plane and upper stepped silhouette.
# Large tree trunks/lamp/foreground excluded. Step silhouette later modeled.
polys={
-10:[[(686,686),(720,660),(737,635),(754,587),(769,594),(790,614),(823,625),(823,661),(841,635),(861,637),(861,811),(690,826)]],
15:[[(660,653),(695,665),(725,650),(744,611),(765,565),(784,578),(806,607),(820,631),(821,650),(859,652),(876,625),(901,623),(901,842),(661,850)]],
40:[[(639,670),(650,646),(682,646),(682,673),(729,669),(740,620),(756,585),(777,555),(792,582),(814,599),(826,660),(853,665),(884,661),(886,634),(921,634),(926,850),(640,854)]],
60:[[(630,640),(665,640),(670,672),(725,672),(743,598),(763,579),(784,550),(799,579),(817,600),(830,666),(868,674),(904,638),(932,640),(933,852),(691,852),(673,826),(630,796)]]}
ex={-10:[(688,779,716,817),(818,794,852,834)],15:[(740,806,802,856),(870,809,902,861)],40:[(673,820,711,859),(852,821,889,858)],60:[(688,810,745,873),(757,832,780,864)]}
def project(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
A=[];V=[]
for z,poly in polys.items():
 im=np.asarray(Image.open(p/f'view-{z}.jpg').convert('RGB'),dtype='f4')/255;mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],255)
 for u,v,U,VV in ex.get(z,[]):mask[v:VV,u:U]=0
 uv=project(P,z);pred=project(P0,z);res=np.array(obs[z])-pred;d0=np.stack([np.interp(xx,axes,res[:,0,k]) for k in [0,1]],-1);d1=np.stack([np.interp(xx,axes,res[:,1,k]) for k in [0,1]],-1);t=np.clip((yy-r['lowerWindowCenterY'])/r['levelSpacingM'],0,1)[...,None];uv+=np.clip(t*d0+(1-t)*d1,-7,7);u,v=uv[...,0].astype('f4'),uv[...,1].astype('f4');col=cv2.remap(im,u,v,cv2.INTER_CUBIC);ok=cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0
 # Strip bright sky bleeding and green foliage in lower field; all masked
 # original source pixels retained in original training crops.
 ok&=~((col[...,0]>.88)&(col[...,1]>.72)&(col[...,2]>.62)&(yy>17))
 A.append(col);V.append(ok)
A=np.stack(A);V=np.stack(V);j=list(polys).index(40);low=np.stack([cv2.GaussianBlur(v,(0,0),2) for v in A]);agree=(np.mean(abs(low-low[j:j+1]),axis=-1)<.17)&V;confirm=V[j]&(agree.sum(0)>=2);valid=V[j].copy();rgb=A[j].copy()
for i in [3,1,0]:
 add=(~valid)&V[i];rgb=np.where(add[...,None],A[i],rgb);valid|=V[i]
alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/4,0,1);Image.fromarray((np.clip(np.concatenate([rgb,alpha[...,None]],-1),0,1)*255).astype('u1'),'RGBA').save(p/'front-native-692-rgba.png')
report={'centerXZ':C.tolist(),'eastNormalAngleDeg':r['orientationEastDeg'],'alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'actualSourceTexels':int(valid.sum()),'corroboratedTexels':int(confirm.sum()),'corroboratedAreaM2':float(confirm.mean()*(n1-n0)*(y1-y0)),'primaryCamera':40,'limits':'Approximate upright window-plane local projection and actual source masks. Central crown towers protrude; model solid stepped geometry before integration. Crown edge and lower areas incomplete.'};(p/'front-native-692-report-private.json').write_text(json.dumps(report,indent=2));print(report)
