"""Fit a static waterfront wall from corrected KartaView stereo 050.
Only a local subset passing stereo and OSM proximity checks is used. Source
camera vertical datum assumed 1.65 m; no survey precision implied.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('alignment',type=Path);p.add_argument('dense',type=Path);p.add_argument('photo',type=Path);p.add_argument('report',type=Path);p.add_argument('texture',type=Path);a=p.parse_args()
m=json.loads(a.alignment.read_text())['models'][0];c=m['localAlignment'];assert c['accepted'];S=np.array(c['sourceCenter']);D=np.array(c['destinationCenter']);O=np.array(c['rotation']);scale=c['scaleM'];cam=next(iter(m['camera'].values()));k=cam['params'][3]
data=np.load(a.dense);v,u=np.where(data['valid']);d=data['depth'][v,u];K=data['K'];R=data['R'];t=data['t'];q=np.column_stack([u,v,np.ones(len(u))])@np.linalg.inv(K).T*d[:,None];world=((q-t)@R-S*scale)@O+D
rows=np.array(json.loads(Path('data/promenade-osm.json').read_text())['rows']);offset=world[:,0]-np.interp(world[:,2],rows[:,0],rows[:,3])
select=abs(offset)<5;P=world[select];rng=np.random.default_rng(1);best=None
for _ in range(1500):
 q=P[rng.choice(len(P),2,replace=False)]
 if abs(q[0,2]-q[1,2])<2:continue
 slope=(q[0,0]-q[1,0])/(q[0,2]-q[1,2]);b=q[0,0]-slope*q[0,2]
 if not .1<slope<.6:continue
 err=abs(P[:,0]-slope*P[:,2]-b)
 n=int((err<.6).sum())
 if best is None or n>best[0]:best=(n,err<.6)
assert best and best[0]>1000
Q=P[best[1]];slope,b=np.polyfit(Q[:,2],Q[:,0],1)
res=np.abs(Q[:,0]-slope*Q[:,2]-b)/np.sqrt(1+slope*slope);mapoffset=Q[:,0]-np.interp(Q[:,2],rows[:,0],rows[:,3])
zlo,zhi=np.percentile(Q[:,2],[5,95]);ylo,yhi=np.percentile(Q[:,1],[5,95])
# Project observed top/bottom wall edge traces into the fitted plane.
center=(-t@R-S*scale)@O+D
def intersect(pts):
 uv=np.array(pts,dtype=np.float32)*[.48,.48];ud=cv2.undistortPoints(uv[:,None,:].astype('float32'),K,np.array([k,0,0,0,0]),P=K)[:,0,:]
 ray=np.column_stack([ud,np.ones(len(ud))])@np.linalg.inv(K).T@R@O
 l=(b+slope*center[2]-center[0])/(ray[:,0]-slope*ray[:,2]);return center+l[:,None]*ray
top=intersect([(450,500),(550,494),(650,483),(750,477),(850,471),(950,463)])
bottom=intersect([(450,571),(550,562),(650,555),(750,550),(850,543),(950,537)])
report={'license':'CC BY-SA 4.0','credit':'© Grab and KartaView Contributors','sourceRef':50,'inliers':len(Q),'totalSupported':len(world),'plane':{'slope':float(slope),'intercept':float(b)},'medianPlaneDistanceM':float(np.median(res)),'medianMapOffsetM':float(np.median(mapoffset)),
 'observedZ5_95':[float(zlo),float(zhi)],'observedY5_95':[float(ylo),float(yhi)],'topEdgeRays':top.tolist(),'bottomEdgeRays':bottom.tolist(),'topMedianM':float(np.median(top[:,1])),'bottomMedianM':float(np.median(bottom[:,1])),'gpsCameraMedianHoldoutM':c['gpsHoldoutMedianM'],'assumedCameraHeightM':1.65,'disclaimer':'single fitted static plane; crest traced from photograph, relative vertical datum assumed; uncertain GPS and camera pose'}
# Rectify the actual photographed wall to the fitted plane. Restrict output
# to conservative support and mask foreground/occlusions using the dense
# plane's agreement; softly feather the mask, leaving gaps transparent.
W,H=768,160;zz,yy=np.meshgrid(np.linspace(zlo,zhi,W),np.linspace(yhi,ylo,H))
xyz=np.stack([slope*zz+b,yy,zz],axis=-1);sfm=((xyz-D)@O.T+S*scale);cp=sfm@R.T+t
xy=cp[:,:,:2]/cp[:,:,2:3];r2=np.sum(xy*xy,axis=-1);xyD=xy*(1+k*r2[:,:,None]);ref=xyD@K[:2,:2].T+K[:2,2]
im=np.array(Image.open(a.photo).convert('RGB'));f=im.shape[1]/480;fx=(ref[:,:,0]*f).astype('float32');fy=(ref[:,:,1]*f).astype('float32');rgb=cv2.remap(im,fx,fy,cv2.INTER_LINEAR)
# Match dense points to the fitted plane; expand valid local regions slightly
# to fill texture sampling holes, not large gaps or background objects.
support=np.zeros(data['valid'].shape,'uint8');keep=(np.abs(world[:,0]-slope*world[:,2]-b)<.65)&(np.abs(offset)<5)
support[v[keep],u[keep]]=255
support=cv2.morphologyEx(support,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));support=cv2.dilate(support,np.ones((3,3),np.uint8));support=cv2.GaussianBlur(support,(5,5),.8)
# dense images are undistorted; use undistorted pixel projection for masks.
u0=(xy[:,:,0]*K[0,0]+K[0,2]).astype('float32');v0=(xy[:,:,1]*K[1,1]+K[1,2]).astype('float32');alpha=cv2.remap(support,u0,v0,cv2.INTER_LINEAR)
# Fade the perimeter into the prior existing wall instead of abrupt edges.
edge=np.minimum.reduce([np.clip(np.arange(W)[None,:]/14,0,1)+np.zeros((H,W)),np.clip((W-1-np.arange(W))[None,:]/14,0,1)+np.zeros((H,W)),np.clip(np.arange(H)[:,None]/9,0,1)+np.zeros((H,W)),np.clip((H-1-np.arange(H))[:,None]/9,0,1)+np.zeros((H,W))])
alpha=np.uint8(alpha*edge)
out=np.dstack([rgb,alpha]);a.texture.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(out,'RGBA').save(a.texture,quality=88)
report['rectification']={'zMin':float(zlo),'zMax':float(zhi),'yMin':float(ylo),'yMax':float(yhi),'width':W,'height':H,'coverage':float(np.mean(alpha>128))}
a.report.write_text(json.dumps(report,indent=2));print(report)
