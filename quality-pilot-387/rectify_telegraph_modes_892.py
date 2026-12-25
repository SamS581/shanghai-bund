"""Native planar façade radiance for Great Northern Telegraph Building.
Training source calibrated plane, licensed public 2025 CC0 day and 2024
CC-BY night photographs. Manually matched window-center controls, reserved
source controls, no whole-photo holdout used. Mask explicit lamp, sky,
traffic and people. The fixed planar atlas is not exact relief geometry."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw
cv2.setNumThreads(1);d=Path('quality-pilot-387/telegraph-front-889');r=json.load(open(d/'plane-890-public.json'));C=np.array(r['frontPlaneCenterXZ']);E=np.array(r['eastNormalXZ']);T=np.array(r['alongAxisXZ']);M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};ref=M[260]
def proj(P,q):
 v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T
 return v[...,:2]/np.maximum(v[...,2:3],1e-8)*q['focalPx']+np.array(q['imageSize'])/2
def plane(k,p):
 q=M[k];cam=np.array(q['cameraWorldM']);ray=np.array(q['rotationWorldToCamera']).T@np.r_[(np.array(p)-np.array(q['imageSize'])/2)/q['focalPx'],1];a=((C-cam[[0,2]])@E)/(ray[[0,2]]@E);X=cam+a*ray;return [(X[[0,2]]-C)@T,X[1]]
# Bounds from matched central stable source positions, front wall outer edge
# estimates across three views. Reserve 279 source outline check.
edge={237:[[393,380],[890,370],[390,550],[890,545]],260:[[377,380],[864,379],[376,558],[861,557]],279:[[395,379],[835,393],[395,558],[834,565]]}
edgeworld={str(k):[plane(k,p) for p in a] for k,a in edge.items()};lo=float(np.median([a[0][0] for k,a in edgeworld.items() if k!='279']));hi=float(np.median([a[1][0] for k,a in edgeworld.items() if k!='279']))
# Front coordinates measured from source train anchors. Nominal public image
# width 1600; all texture samples rescaled to original pixels.
A=np.array([[535,345],[585,345],[632,346],[678,347],[724,347],
[535,435],[585,435],[632,436],[678,436],[724,436],
[535,525],[585,525],[678,525],[724,525]],np.float32)
Bday=np.array([[766,303],[855,324],[945,341],[1017,359],[1088,374],
[770,500],[864,519],[946,536],[1021,553],[1090,568],
[770,694],[864,709],[1024,735],[1092,749]],np.float32)
Bnight=np.array([[612,384],[704,383],[795,382],[882,381],[977,380],
[600,548],[702,548],[795,547],[883,546],[975,545],
[599,712],[702,712],[883,709],[975,708]],np.float32)
reserve=[2,6,11,13];fit=[i for i in range(len(A)) if i not in reserve]
W,H=2048,1500;bottom=-3.4;top=20.8;uu,vv=np.meshgrid(np.linspace(lo,hi,W),np.linspace(top,bottom,H));XZ=C+uu[...,None]*T;P=np.stack([XZ[...,0],vv,XZ[...,1]],-1);uv=proj(P,ref).astype(np.float32)
stats={};modeImages={}
public={
 'day':('Great Northern Telegraph Building 20250501.jpg',Bday,[(385,122),(409,56),(687,95),(713,163),(1258,257),(1318,351),(1363,986),(400,992)],[(1110,475,1165,1035),(1135,485,1259,554)]),
 'night':('Bangkok Bank Building in Shanghai (Former Great Northern Telegraph Building) (2024) - img 03.jpg',Bnight,[(303,310),(366,245),(547,246),(573,293),(1002,280),(1031,232),(1224,229),(1320,450),(1375,963),(241,963)],[(596,462,651,1000),(215,956,1400,1200)])
}
for mode,(fname,B,poly,excluded) in public.items():
 # reference crop pixel to nominal public photo; fit central controls.
 Hm,_=cv2.findHomography(A[fit],B[fit],cv2.RANSAC,12.0,maxIters=5000,confidence=.995);assert Hm is not None
 pred=cv2.perspectiveTransform(A.reshape(-1,1,2),Hm).reshape(-1,2);err=np.linalg.norm(pred-B,axis=1)
 im=np.array(Image.open(d/fname).convert('RGB'));h,w=im.shape[:2];factor=w/1600
 pts=cv2.perspectiveTransform(uv.reshape(-1,1,2),Hm).reshape(H,W,2)*factor
 mask=np.zeros((h,w),'u1');cv2.fillPoly(mask,[np.rint(np.array(poly)*factor).astype('i4')],255)
 for x0,y0,x1,y1 in excluded:cv2.rectangle(mask,(int(x0*factor),int(y0*factor)),(int(x1*factor),int(y1*factor)),0,-1)
 rgb=cv2.remap(im,pts[...,0].astype('f4'),pts[...,1].astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 ma=cv2.remap(mask,pts[...,0].astype('f4'),pts[...,1].astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
 # Omit all lower region where traffic/people may project and actual dome/sky.
 ma[(vv<-.45)|(vv>16.8)]=0
 rgba=np.dstack([rgb,ma]);Image.fromarray(rgba).save(d/f'{mode}-front-892-rgba.png')
 stats[mode]={'fitMedianNominalPx':float(np.median(err[fit])),'reserveMedianNominalPx':float(np.median(err[reserve])),'reserveErrorsNominalPx':err[reserve].tolist(),'maskCoverage':float(np.mean(ma>0)),'controlCount':len(fit),'reserveCount':len(reserve)}
 modeImages[mode]=Image.fromarray(rgba)
# Native dusk source projection onto measured plane, view-angle primary
# and masks from actual source segment. Farther peers fill only holes.
pose={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};rgb0=np.zeros((H,W,3),'u1');ma0=np.zeros((H,W),bool);count=np.zeros((H,W),'u1');per=[]
for k in [260,269,251,237,279,218]:
 q=M[k];po=pose[q['sourceId']];ray=P-np.array(po['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);loc=ray@np.array(po['rotationCameraToWorld']);lon=np.mod(np.arctan2(loc[...,0],-loc[...,2])/(2*np.pi),1);lat=.5-np.arcsin(np.clip(loc[...,1]/dist,-1,1))/np.pi
 im=np.asarray(Image.open(Path('native-route-train')/(q['sourceId']+'.jpg')).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 semim=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));sem=semim[np.clip((lat*semim.shape[0]).astype(int),0,semim.shape[0]-1),(lon*semim.shape[1]).astype(int)%semim.shape[1]]
 ok=np.isin(sem,[2,6,7])&(vv>-.45)&(vv<16.8);ok=cv2.erode(ok.astype('u1'),np.ones((5,5),'u1'))>0
 use=ok&~ma0;rgb0[use]=rgb[use];ma0|=ok;count+=ok;per.append({'key':k,'validPixels':int(ok.sum())})
rgba=np.dstack([rgb0,ma0.astype('u1')*255]);Image.fromarray(rgba).save(d/'dusk-front-892-rgba.png');modeImages['dusk']=Image.fromarray(rgba);stats['dusk']={'maskCoverage':float(ma0.mean()),'multipleSourcePixels':int((count>1).sum()),'sourcePixelCounts':per}
out=Image.new('RGB',(1800,520),'#202020');g=ImageDraw.Draw(out)
for i,k in enumerate(['day','dusk','night']):
 im=modeImages[k].copy();im.thumbnail((600,490));out.paste(im,(i*600,20),im.getchannel('A'));g.text((i*600+4,3),k+' fixed plane atlas, masked',fill='white')
out.save(d/'mode-atlas-892-proof-private.jpg',quality=94)
rep={'centerXZ':C.tolist(),'eastNormalXZ':E.tolist(),'alongAxisXZ':T.tolist(),'alongRangeM':[lo,hi],'heightRangeM':[bottom,top],'edgeWorldAlongHeightM':edgeworld,'stats':stats,'limits':'Day/night homography from matched central window centers; relief and oblique side not perfectly planar; reserve controls independent of fit. Explicit foreground/light mask. Dusk actual source semantic gate, no whole-photo holdout used. Actual physical geometry rendering required.'};(d/'atlas-892-public.json').write_text(json.dumps(rep,indent=2));print(rep)
