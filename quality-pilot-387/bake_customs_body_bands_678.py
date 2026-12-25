"""Bake actual visible upper/lower exterior bands from native source photos.
The relief cornices and hidden surfaces remain modelled. This is an auxiliary
radiance atlas, not source imagery stretched over 3D roof pavilions."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
p=Path('quality-pilot-387/customs-front-661');s=p.parent/'customs-side-672';m=json.load(open(p/'main-facade-663-report-private.json'));b=json.load(open(p/'main-body-corners-671-private.json'));r=json.load(open(s/'north-side-axes-673-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)])
# Native polygons around clear facade portions only, excluding upper roof,
# adjoining grey building, edge trees and lamps. Main tall-window band uses
# separately validated 663/674 atlases rather than these auxiliary bands.
east={20:[[(609,642),(821,600),(821,611),(609,654)],[(609,780),(821,772),(821,810),(609,816)]],195:[[(621,611),(824,641),(824,657),(621,627)],[(621,767),(824,779),(824,821),(621,816)]],220:[[(645,627),(803,654),(803,667),(645,640)],[(647,759),(803,767),(803,804),(647,804)]]}
north={25:[[(793,590),(936,618),(936,632),(793,603)],[(794,769),(938,776),(938,812),(794,811)]],45:[[(835,582),(947,622),(947,635),(835,592)],[(835,777),(947,785),(947,815),(835,818)]]}
reports={}
for face,folder,polys,primary in [('east',p,east,20),('north',s,north,45)]:
 W,H=(1200,900) if face=='east' else (900,900);u0,u1=b['alongRangeM'] if face=='east' else [r['rearEMedian'],b['cornerPlaneOffsetM']];y0,y1=0.8,34.0;xx,yy=np.meshgrid(np.linspace(u0,u1,W,endpoint=False)+(u1-u0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5)
 XZ=C+(E*b['cornerPlaneOffsetM']+N*xx[...,None] if face=='east' else N*b['alongRangeM'][1]+E*xx[...,None]);P=np.stack([XZ[...,0],yy,XZ[...,1]],-1);M={int(q['key'].split('view-')[1]):q for q in json.load(open(folder/'manifest.json'))['sources']};A=[];V=[]
 for k,pol in polys.items():
  q=M[k];im=np.asarray(Image.open(folder/f'view-{k}.jpg').convert('RGB'),dtype='f4')/255;mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[np.array(v,'i4') for v in pol],255);# Remove real exterior lamps from wall atlas; a physical lamp is separate.
  exclusions={20:[(714,782,782,827)],195:[(617,783,664,828),(744,785,785,829)],220:[(735,767,789,816)]} if face=='east' else {25:[(789,782,837,820)],45:[(840,793,884,824)]}
  for x0,v0,x1,v1 in exclusions.get(k,[]):mask[v0:v1,x0:x1]=0
  z=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];uv=(z[...,:2]/z[...,2:]*K[:2]+K[2:])*np.array(q['imageSize']);u,v=uv[...,0].astype('f4'),uv[...,1].astype('f4');col=cv2.remap(im,u,v,cv2.INTER_CUBIC);ok=(cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0);A.append(col);V.append(ok)
 A=np.stack(A);V=np.stack(V);j=list(polys).index(primary);rgb=A[j].copy();valid=V[j].copy()
 for i in range(len(polys)):
  if i==j:continue
  add=(~valid)&V[i];rgb=np.where(add[...,None],A[i],rgb);valid|=V[i]
 low=np.stack([cv2.GaussianBlur(q,(0,0),2) for q in A]);agree=(V&(np.mean(abs(low-low[j:j+1]),axis=-1)<.2)).sum(0)>=2;confirmed=V[j]&agree
 # Keep window texture band unchanged. The band masks are deliberately
 # narrow because of cornice non-planarity and moving ground occluders.
 band=(yy<b['heightRangeM'][0])|(yy>b['heightRangeM'][1]);valid&=band;confirmed&=band
 alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/5,0,1);Image.fromarray((np.clip(np.concatenate([rgb,alpha[...,None]],-1),0,1)*255).astype('u1'),'RGBA').save(s/f'{face}-bands-678-rgba.png')
 reports[face]={'alongRangeM':[u0,u1],'heightRangeM':[y0,y1],'resolution':[W,H],'actualSourceTexels':int(valid.sum()),'corroboratedTexels':int(confirmed.sum()),'areaM2':float(confirmed.mean()*(u1-u0)*(y1-y0)),'limits':'Bounded auxiliary source colors from upper/lower observed flat bands; overhang depth not measured.'}
(s/'body-bands-678-report-private.json').write_text(json.dumps(reports,indent=2));print(reports)
