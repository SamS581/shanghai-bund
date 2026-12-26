"""Measure anonymous location-dependent crowd coverage across observed promenade,
not just the original 6.4 m conservative walk corridor. Train source semantic
lattice and static stereo ground support; no individual collection/tracking,
no inferred population count. Candidate visual crowd may only occupy supported
physical ground outside navigation envelope. No navigation expansion."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');d=p/'wide-edge-crowd-1180';d.mkdir(exist_ok=True);cv2.setNumThreads(1)
env=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
m=json.load(open('release382/Full-scene/scene-manifest.json'));pav=m['pavement'];rail=np.asarray(json.load(open(p/'rail-crest-current-549-private.json')))
west=m['westBorder']['nodes'];zn=np.array([q['zM'] for q in west]);off=np.array([q['smoothOffsetM'] for q in west])
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
Z=np.arange(max(env[0,0],rail[0,0],zn.min())+1,min(env[-1,0],rail[-1,0],zn.max())-1,.7)
cx=np.interp(Z,env[:,0],env[:,1]);L=cx+np.interp(Z,zn,off);U=np.interp(Z,rail[:,0],rail[:,1]);safeL=cx+np.interp(Z,env[:,0],env[:,2]);safeU=cx+np.interp(Z,env[:,0],env[:,3])
# Sample actual horizontal distance from an interpolated west retaining
# line, not uniform fractions of unknown inferred widths.
offset=np.arange(.65,26.,.60);X=L[:,None]+offset[None,:]
def ground(X,Z):
 a,b,c=pav['planeYXZ'];Y=a*X+b*Z+c
 for q in pav['planeBands']:
  lo,hi=q['blendZ'];t=np.clip((Z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=q['planeYXZ'];Y=Y*(1-t)+(a*X+b*Z+c)*t
 return Y
Y=ground(X,Z[:,None]);allowed=(X<U[:,None]-.65)&((X<safeL[:,None]-.55)|(X>safeU[:,None]+.55))
# all supported lattice cells (including central samples) for source
# occupancy visualization and ground measurement.
inside=(X<U[:,None]-.55);Z0=np.broadcast_to(Z[:,None,None],(*X.shape,3));X0=np.broadcast_to(X[:,:,None],Z0.shape);Y0=Y[:,:,None]+np.array([.62,1.04,1.50])
P=np.stack([X0,Y0,Z0],-1);hits=np.zeros(P.shape[:-1],np.int32);eligible=np.zeros_like(hits);views=np.zeros(X.shape,np.int32);ground_views=np.zeros(X.shape,np.uint16);ground_points=np.zeros(X.shape,np.uint32)
cells=np.stack([X,np.broadcast_to(Z[:,None],X.shape)],-1)
for k,q in enumerate(poses):
 C=np.array(q['cameraLocalM']);rows=np.flatnonzero(abs(Z-C[2])<29)
 if not len(rows):continue
 x=P[rows]-C;dist=np.linalg.norm(x,axis=-1);r=x@np.asarray(q['rotationCameraToWorld']);U0=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);V0=.5-np.arcsin(np.clip(r[...,1]/np.maximum(dist,1e-7),-1,1))/np.pi
 sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));h,w=lab.shape;L0=lab[np.clip((V0*h).astype(int),0,h-1),(U0*w).astype(int)%w]
 ok=(dist>4)&(dist<26)&inside[rows,:,None]
 eligible[rows]+=ok;hits[rows]+=ok&np.isin(L0,[11,12]);views[rows]+=np.any(ok,axis=2)
 D=np.load(Path('capture/depth')/(sid+'.npz'));dh,dw=D['shape'];vi,ui=np.divmod(D['index'],dw);lon=(ui+.5)/dw*2*np.pi;lat=(.5-(vi+.5)/dh)*np.pi
 sel=(D['depth']<31.)&(D['depth']>2.0)&(D['agree']>=2);lab0=lab[np.clip(((vi+.5)/dh*h).astype(int),0,h-1),np.clip(((ui+.5)/dw*w).astype(int),0,w-1)]
 sel&=np.isin(lab0,[0,1]);rr=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1)[sel]
 point=rr@np.asarray(q['rotationCameraToWorld']).T*D['depth'][sel,None]+C
 good=(abs(point[:,1]-ground(point[:,0],point[:,2]))<.30)&(point[:,2]>Z[0]-.8)&(point[:,2]<Z[-1]+.8);point=point[good][:,[0,2]]
 if len(point):
  flat=cells[rows].reshape(-1,2);dist,ind=cKDTree(point).query(flat,k=1,distance_upper_bound=.58,workers=1);count=np.isfinite(dist).reshape(len(rows),len(offset))&inside[rows];ground_views[rows]+=count
  # count supported point-camera links, not number of points (avoid source density bias)
  ground_points[rows]+=count
 if k%24==0:print('1180',k,'coverage',int(np.sum(ground_views>=3)),flush=True)
S=hits.sum(-1)/np.maximum(eligible.sum(-1),1);sm=gaussian_filter(S,(2.0,.65),mode='nearest');sm[(views<4)|(~inside)]=0
supported=allowed&(ground_views>=3)&(views>=4);np.savez_compressed(d/'wide-occupancy-1180-private.npz',Z=Z,X=X,Y=Y,L=L,U=U,cx=cx,safeL=safeL,safeU=safeU,occupancy=sm,groundViews=ground_views,semanticViews=views,supported=supported,inside=inside)
regions={'westEdge':supported&(X<L[:,None]+2.25),'eastEdge':supported&(X>U[:,None]-2.25),'outsideCenter':supported}
rows=[]
for name,g in regions.items():rows.append({'region':name,'groundQualifiedCells':int(g.sum()),'meanSourcePersonClassCoverage':float(sm[g].mean()) if g.any() else 0,'medianIndependentGroundViews':float(np.median(ground_views[g])) if g.any() else 0})
report={'trainingCameras':len(poses),'longitudinalSamples':len(Z),'lateralSpacingM':.6,'longitudinalSpacingM':.7,'medianMappedPhysicalWidthM':float(np.median(U-L)),'medianConservativeWidthM':float(np.median(safeU-safeL)),'supportedOutsideNavigationCells':int(supported.sum()),'supportedOutsideNavigationAreaApproxM2':float(supported.sum()*.6*.7),'regions':rows,'limits':'Mapped west border and rail, stereo ground points from 3+ distinct training cameras within .58 m, anonymous person-class torso occupancy, not real individuals, exact tracked positions or counts. Static semantic ground support outside the current navigation envelope does not certify walkability.'}
(d/'wide-occupancy-1180-public.json').write_text(json.dumps(report,indent=2));image=np.uint8(np.clip(sm.T/.5,0,1)*255);rgb=np.stack([image,np.uint8(image*.72),np.uint8(255-image)],-1);rgb[~supported.T]=np.where(inside.T[~supported.T,None],np.array([57,58,62],np.uint8),np.array([18,18,18],np.uint8));im=Image.fromarray(rgb).resize((1440,450),Image.Resampling.NEAREST);proof=Image.new('RGB',(1560,498),'#222');proof.paste(im,(95,29));draw=ImageDraw.Draw(proof);draw.text((7,4),'Ground-and-multiview supported, outside walking envelope: blue low anonymous crowd coverage; orange high',fill='white')
for k,o in enumerate(offset):
 if k%5==0:draw.text((4,29+int(k*450/len(offset))),f'{o:.1f}m from west border',fill='white')
proof.save(d/'wide-occupancy-1180-proof-private.jpg',quality=94);print(json.dumps(report,indent=2))
