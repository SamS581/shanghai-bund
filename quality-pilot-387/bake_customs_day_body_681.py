"""Native licensed daytime wall textures tied to measured facade window axes.
East uses clear 2019 oblique capture, north uses partial 2024 capture; both
remain separate from dusk/night. Visible source masks exclude foreground
occlusions, daylight color remains an approximate transfer."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image
p=Path('quality-pilot-387');d=p/'customs-front-661';s=p/'customs-side-672';m=json.load(open(d/'main-facade-663-report-private.json'));b=json.load(open(d/'main-body-corners-671-private.json'));r=json.load(open(d/'window-axes-662-private.json'));nr=json.load(open(s/'north-side-axes-673-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);q={v['key']:v for v in json.load(open(p/'customs-hsbc-day-610/manifest.json'))['sources']};east=np.asarray(Image.open(p/'customs-hsbc-day-610/south2019wide-customs.png').convert('RGBA'),dtype='f4')/255;north=np.asarray(Image.open(p/'customs-hsbc-day-610/north2024-customs.png').convert('RGBA'),dtype='f4')/255
def proj(X,k):
 z=q[k];v=(X-np.array(z['cameraWorldM']))@np.array(z['rotationWorldToCamera']).T;K=z['intrinsicsNormalized'];return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(z['imageSize'])
W,H=1100,620;n0,n1=b['alongRangeM'];y0,y1=b['heightRangeM'];xx,yy=np.meshgrid(np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5)
# Actual native upper/lower strip endpoints in 2019 photo. Lower edge
# partly cropped/occluded by AC units, so this is local appearance alignment
# and will never be presented as a new geometry calibration.
axes=r['alongCenterM']+np.array([-2*r['internalBaySpacingM']-r['outerBaySpacingM'],-2*r['internalBaySpacingM'],-r['internalBaySpacingM'],0,r['internalBaySpacingM'],2*r['internalBaySpacingM'],2*r['internalBaySpacingM']+r['outerBaySpacingM']])
top=np.array([[432,888],[499,915],[541,931],[583,947],[621,963],[660,975],[728,996]])
bottom=np.array([[433,1280],[500,1291],[541,1301],[583,1310],[622,1314],[661,1319],[728,1328]])
U0=np.interp(xx,np.r_[n0,axes,n1],np.r_[397,top[:,0],763]);U1=np.interp(xx,np.r_[n0,axes,n1],np.r_[396,bottom[:,0],770]);V0=np.interp(xx,np.r_[n0,axes,n1],np.r_[867,top[:,1],981]);V1=np.interp(xx,np.r_[n0,axes,n1],np.r_[1284,bottom[:,1],1330])
t=np.clip((yy-r['bottomY'])/(r['topY']-r['bottomY']),0,1);u=(t*U0+(1-t)*U1).astype('f4');v=(t*V0+(1-t)*V1).astype('f4')
rgba=cv2.remap(east,u,v,cv2.INTER_CUBIC);alpha=np.clip(rgba[...,3],0,1)
# remove lower source AC units and masked bottom crop, which are texture
# occluders, not the wall surface.
alpha*=np.clip((1272-v)/20,0,1)*np.clip((r['topY']-yy)/.25,0,1)*np.clip((yy-r['bottomY'])/.25,0,1);rgba[...,3]=alpha
Image.fromarray((np.clip(rgba,0,1)*255).astype('u1'),'RGBA').save(s/'east-body-day-681-rgba.png')
# Actual partial north side, with small measured source correction at
# visible upper strip centers; only the visible region is textured.
e0,e1=nr['rearEMedian'],b['cornerPlaneOffsetM'];Wn,Hn=900,620;ee,Y=np.meshgrid(np.linspace(e0,e1,Wn,endpoint=False)+(e1-e0)/Wn*.5,np.linspace(y1,y0,Hn,endpoint=False)-(y1-y0)/Hn*.5);XZ=C+N*nr['normalAlongN_M']+E*ee[...,None];P=np.stack([XZ[...,0],Y,XZ[...,1]],-1);uv=proj(P,'north2024-customs');pred=proj(np.array(nr['windowWorldM']),'north2024-customs')[:,0];actual=np.array([[800,1181],[991,1209],[1084,1227]]);res=actual-pred[:3];order=np.argsort(nr['windowEOffsetsM'][:3]);et=np.array(nr['windowEOffsetsM'][:3])[order];res=res[order];offset=np.stack([np.interp(ee,et,res[:,i]) for i in range(2)],-1);uv+=np.clip(offset,-35,35);u,v=uv[...,0].astype('f4'),uv[...,1].astype('f4');nrgba=cv2.remap(north,u,v,cv2.INTER_CUBIC);na=np.clip(nrgba[...,3],0,1)
# Keep actual source-side wall and mask air conditioners visible in photo.
na*=((u>680)&(u<1138)&(v<1755))
for x0,y0p,x1,y1p in [(775,1280,837,1328),(972,1300,1044,1354)]:na*=~((u>=x0)&(u<=x1)&(v>=y0p)&(v<=y1p))
# Mild white-balance correction using actual source median stone tone;
# preserves shaded north-face luminance while reducing time-of-day tint.
clip=(na>.8)&(nrgba[...,:3].mean(2)>.12);q0=nrgba[...,:3][clip];clip2=(alpha>.8)&(rgba[...,:3].mean(2)>.28);q1=rgba[...,:3][clip2];c0=np.median(q0,axis=0);c1=np.median(q1,axis=0);ratio=np.clip((c1/c1.mean())/(c0/c0.mean()),.7,1.4);gain=.55+.45*ratio;nrgba[...,:3]*=gain;nrgba[...,3]=na;Image.fromarray((np.clip(nrgba,0,1)*255).astype('u1'),'RGBA').save(s/'north-body-day-681-rgba.png')
rep={'east':{'source':'2019 walkway photographic CC0 source from existing project attribution','alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'actualTexels':int((alpha>.8).sum()),'coverage':float((alpha>.8).mean())},'north':{'source':'Nikolamikovic82 CC0 2024','alongRangeM':[e0,e1],'heightRangeM':[y0,y1],'actualTexels':int((na>.8).sum()),'coverage':float((na>.8).mean()),'whiteBalanceGain':gain.tolist()},'limits':'Actual licensed source textures locally corrected to measured window axes; east bottom partly occluded, north mostly hidden/behind crop. Approx appearance transfer, no matched independent daylight photo.'};(s/'body-day-681-report-private.json').write_text(json.dumps(rep,indent=2));print(rep)
