"""Native dusk multi-view and separate licensed historic day/night source
radiance for the Russo-Chinese Bank (measured upright front). Exclude
branches, sky, lamp flare and lower pedestrians. Unobserved remains PBR."""
from pathlib import Path
import numpy as np,json,cv2,hashlib
from PIL import Image
p=Path('quality-pilot-387');d=p/'russo-front-792';s=p/'white-facade-front-707';m=json.load(open(d/'window-axes-792-private.json'));b=json.load(open(d/'outline-794-private.json'))['fit'];M={int(q['key'].split('view-')[1]):q for q in json.load(open(s/'manifest.json'))['sources']};C=np.array(m['centerXZ']);ang=np.deg2rad(m['orientationEastDeg']);N=np.array([np.sin(ang),-np.cos(ang)]);axes=np.array(m['windowAxesAlongM']);Y=m['upperWindowCenterY'];corn=b['corniceBottom']['medianAlongHeightM'][1]
n0=b['leftEdge']['medianAlongHeightM'][0];n1=b['rightEdge']['medianAlongHeightM'][0];y0,y1=-3.4,14.6;W,H=1024,576;xx,yy=np.meshgrid(np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/(2*W),np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/(2*H));XZ=C+N*xx[...,None];P=np.stack([XZ[...,0],yy,XZ[...,1]],-1);flat=np.stack([xx,yy],-1).astype('f4')
def project(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
polys={15:[(951,732),(1438,727),(1438,809),(1418,830),(1380,846),(1320,846),(1300,829),(1240,840),(1224,820),(1180,842),(1138,836),(1120,816),(1070,830),(1040,845),(1000,840),(951,818)],40:[(926,744),(1285,749),(1280,821),(1251,844),(1221,831),(1195,852),(1152,840),(1118,836),(1082,839),(1052,847),(1022,834),(984,853),(950,843),(926,817)],60:[(887,753),(1152,771),(1150,836),(1136,850),(1104,852),(1078,829),(1045,846),(1010,835),(985,839),(960,849),(934,850),(904,837),(887,813)]}
A=[];V=[]
for k,poly in polys.items():
 im=np.asarray(Image.open(s/f'view-{k}.jpg').convert('RGB'),dtype='f4')/255.;mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],255);uv=project(P,k);rgb=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_CUBIC);ok=cv2.remap(mask,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
 # Remove visible near lamp flare and distinctly green-dark branches.
 ok&=~((rgb[...,0]>.83)&(rgb[...,1]>.65)&(rgb[...,2]>.52)&(yy<8.))
 ok&=~((rgb[...,1]>rgb[...,0]*1.02)&(rgb[...,1]>rgb[...,2]*1.03)&(yy<9.))
 A.append(rgb);V.append(ok)
A=np.stack(A);V=np.stack(V);low=np.stack([cv2.GaussianBlur(v,(0,0),2) for v in A]);rgb=A[0].copy();valid=np.zeros_like(V[0]);confirm=np.zeros_like(valid)
for i in range(len(A)):
 agree=(np.mean(abs(low-low[i:i+1]),axis=-1)<.15)&V;add=(~valid)&V[i]&(agree.sum(0)>=2);rgb=np.where(add[...,None],A[i],rgb);valid|=add;confirm|=V[i]&(agree.sum(0)>=2)
def save(mode,rgb,valid):
 alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/6,0,1);Image.fromarray(np.uint8(np.clip(np.dstack([rgb,alpha]),0,1)*255+.5)).save(d/f'{mode}-front-795-rgba.png');return int(valid.sum())
stats={'dusk':{'corroboratedTexels':save('dusk',rgb,valid),'trainingViews':3,'source':'Mapillary CC BY-SA 4.0, three frozen training views only'}}
# Day and night source layout correspondences on five actual upper opening
# axes and lower cornice. Source night right window obscured, omit it.
sources={
 'day':(p/'daylight-west-781/fischer-2012-view3.jpg',np.array([[2987,1635],[3053,1633],[3115,1632],[3178,1632],[3240,1631]],'f4'),np.array([[2987,1586],[3053,1585],[3115,1584],[3178,1584],[3240,1583]],'f4'),[0,1,2,3,4],'J. Patrick Fischer 2012, CC BY-SA 4.0','https://commons.wikimedia.org/wiki/File:2012_Bund_Shanghai-3.jpg'),
 'night':(d/'siyuwj-2019-night.jpg',np.array([[1340,1382],[1920,1385],[2428,1385],[2940,1382]],'f4'),np.array([[1340,1000],[1920,1000],[2428,1000],[2940,1000]],'f4'),[0,1,2,3],'Siyuwj 2019, CC BY-SA 4.0','https://commons.wikimedia.org/wiki/File:The_Bund_at_night,_2019-10-17_08.jpg')
}
for mode,(file,win,roof,ix,credit,url) in sources.items():
 world=np.array([[axes[i],Y] for i in ix]+[[axes[i],corn] for i in ix],np.float32);uv=np.concatenate([win,roof]);te=[1,len(ix)+2];tr=[i for i in range(len(world)) if i not in te];H0,_=cv2.findHomography(world[tr],uv[tr]);pred=cv2.perspectiveTransform(world[None],H0)[0];e=np.linalg.norm(pred-uv,axis=1);H0,_=cv2.findHomography(world,uv);pos=cv2.perspectiveTransform(flat,H0);img=np.asarray(Image.open(file).convert('RGB'),dtype='f4')/255.;rgb=cv2.remap(img,pos[...,0],pos[...,1],cv2.INTER_CUBIC)
 if mode=='day':ok=(pos[...,0]>2938)&(pos[...,0]<3306)&(pos[...,1]>1557)&(pos[...,1]<1698)
 else:
  # Upper building and three clear upper windows only, lower/outer
  # canopy not texture. Manually delineated source in 1200x800 coordinates.
  poly=np.array([(239,203),(954,203),(956,275),(801,278),(768,299),(743,350),(739,387),(676,389),(649,394),(598,396),(546,394),(508,394),(464,390),(421,391),(390,386),(302,370),(251,333)],'f4')*np.array([img.shape[1]/1200,img.shape[0]/800]);mask=np.zeros(img.shape[:2],'u1');cv2.fillPoly(mask,[poly.astype('i4')],255);ok=cv2.remap(mask,pos[...,0],pos[...,1],cv2.INTER_NEAREST)>0
 stats[mode]={'source':credit,'sourcePage':url,'sourceSHA256':hashlib.sha256(file.read_bytes()).hexdigest(),'nativeSize':list(img.shape[:2][::-1]),'reservedMedianPx':float(np.median(e[te])),'reservedMaxPx':float(e[te].max()),'coveredTexels':save(mode,rgb,ok),'limits':'Same-source landmark reserve diagnostic, not an independent full photo. Older conditions and exposures differ; select only coherent static visible material.'}
rep={'alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'modes':stats,'limits':'Rectified source textures only on the upright measured front plane. Actual cornice protrusions not perfectly planar; lower portions remain physically modeled. Share-alike source derivatives retained privately.'};(d/'bake-795-private.json').write_text(json.dumps(rep,indent=2));print(rep)
