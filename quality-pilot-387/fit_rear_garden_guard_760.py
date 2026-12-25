"""Photographic rear garden parapet trial. Triangulates the distinct
camera-pole mounting point using two training views, anchors a proposed
rear wall profile to that point and measured vegetation-bed width.
Rear wall shape is inferred; validate training projections before rendering."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'central-garden-747';M={int(q['key'][5:]):q for q in json.load(open(p/'central-road-718/manifest.json'))['sources']}
def proj(P,q):
 C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);Y=(P-C)@R.T;f=q['intrinsicsNormalized'][0];return (.5+f*Y[...,0:2]/Y[...,2:3])*1440,Y[...,2]
tr=[(60,639,798),(80,1303,755)];A=[];b=[]
for sta,x,y in tr:
 q=M[sta];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);f=q['intrinsicsNormalized'][0];r=np.array([(x/1440-.5)/f,(y/1440-.5)/f,1.])@R;r/=np.linalg.norm(r);Q=np.eye(3)-np.outer(r,r);A.append(Q);b.append(Q@C)
P=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0];err=[float(np.linalg.norm(proj(P,M[sta])[0]-[x,y])) for sta,x,y in tr];pr=np.load(d/'seat-profile-748-private.npz')['profile'];D=np.load(d/'bed-width-756-private.npz');z=pr[:,0];x=pr[:,1]-D['width'];g=pr[:,2];shift=P[0]-np.interp(P[2],z,x);x+=shift;height=P[1]-np.interp(P[2],z,g);assert abs(shift)<.8 and .7<height<1.8
V=np.c_[x,g+height,z];np.savez_compressed(d/'rear-guard-profile-760-private.npz',profile=np.c_[z,x,g,np.full(len(z),height)],anchor=P)
for sta,q in M.items():
 if sta not in [15,40,60,80]:continue
 im=Image.open(p/'central-road-718'/(q['key']+'.jpg')).convert('RGB');dr=ImageDraw.Draw(im);uv,vis=proj(V,q)
 for i in range(len(z)-1):
  if min(vis[i],vis[i+1])>0 and ((uv[i]>=0)&(uv[i]<1440)).all() and ((uv[i+1]>=0)&(uv[i+1]<1440)).all():dr.line([tuple(uv[i]),tuple(uv[i+1])],fill='cyan',width=3)
 a,vis=proj(P,q)
 if vis>0:dr.ellipse((a[0]-8,a[1]-8,a[0]+8,a[1]+8),outline='yellow',width=4)
 im.crop((0,450,1440,950)).save(d/f'view-{sta}-rear-guard-760-private.jpg',quality=92)
rep={'anchorTrainingObservations':2,'maxReprojectionErrorPx':max(err),'inferredWallTopAbovePavementM':float(height),'bedRelativeWidthCorrectionM':float(shift),'proposedLengthM':float(z[-1]-z[0]),'limits':'Rear wall profile is an inferred continuous edge guided by one triangulated distinctive mounting location and observed bed width, not a dense measured parapet. Source alignment overlays required.'};(d/'rear-guard-760-public.json').write_text(json.dumps(rep,indent=2));print(rep)
