"""Training-only cross-view measurement of actual garden seating edge.
Fuse static masonry/sidewalk class points around the existing mapped border
to determine whether a coherent ledge profile is supported."""
import json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');out=p/'central-garden-747';out.mkdir(exist_ok=True)
m=json.load(open('release382/Full-scene/scene-manifest.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);B=m['westBorder']['nodes'];bz=np.array([q['zM'] for q in B]);bo=np.array([q['smoothOffsetM'] for q in B])
def ground(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];v=np.clip((z-lo)/(hi-lo),0,1);t=v*v*(3-2*v);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def border(z):return np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -70<q['cameraLocalM'][2]<155];P=[];L=[];C=[];D=[]
for i,q in enumerate(poses):
 id=q['id'];a=np.load(Path('capture/depth')/(id+'.npz'));h,w=a['shape'];v,u=np.divmod(a['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=ray@np.array(q['rotationCameraToWorld']).T*a['depth'][:,None]+q['cameraLocalM']
 labels=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));V=np.clip(((v+.5)/h*labels.shape[0]).astype(int),0,labels.shape[0]-1);U=np.clip(((u+.5)/w*labels.shape[1]).astype(int),0,labels.shape[1]-1);l=labels[V,U]
 x,y,z=X.T;off=x-border(z);dy=y-ground(x,z)
 sel=(z>-40)&(z<130)&(abs(off)<3.2)&(dy>-.75)&(dy<1.65)&np.isin(l,[0,1,2,3,4,8,9])&(a['agree']>=1)&(a['depth']<23)
 if sel.any():
  P.append(X[sel]);L.append(l[sel]);C.append(np.full(sel.sum(),i,'i4'));D.append(np.c_[off[sel],dy[sel]])
P=np.concatenate(P);L=np.concatenate(L);C=np.concatenate(C);D=np.concatenate(D);print('raw',len(P),'labels',np.unique(L,return_counts=True),flush=True)
np.savez_compressed(out/'edge-points-private.npz',points=P.astype('f4'),label=L,camera=C,relative=D.astype('f4'))
# Independent camera support in 10m segments and 10cm cross-section cells.
for start in range(-30,121,10):
 s=(P[:,2]>=start)&(P[:,2]<start+10);x=D[s];lab=L[s];c=C[s];A=np.zeros((24,64,3),'u1')
 for mask,channel in [(np.isin(lab,[0,1]),0),(np.isin(lab,[2,3,4]),2),(np.isin(lab,[8,9]),1)]:
  X=np.floor((x[mask,0]+3.2)/.1).astype(int);Y=np.floor((x[mask,1]+.75)/.1).astype(int);cc=c[mask];v=(X>=0)&(X<64)&(Y>=0)&(Y<24);key=np.unique(np.c_[X[v],Y[v],cc[v]],axis=0);H=np.zeros((24,64),'i4');np.add.at(H,(key[:,1],key[:,0]),1);A[:,:,channel]=np.minimum(H*35,255)
 A[:,32,:]=np.maximum(A[:,32,:],60);A[7,:,:]=np.maximum(A[7,:,:],45)
 Image.fromarray(A[::-1]).resize((640,240),Image.Resampling.NEAREST).save(out/f'cross-{start:+d}-private.png')
r={'trainingCameras':len(poses),'staticSamples':len(P),'classCounts':{str(a):int(b) for a,b in zip(*np.unique(L,return_counts=True))},'limits':'Observed depth points relative to prior border/pavement; cross-section histogram uses distinct camera support, not a selected seat profile.'};(out/'measure-747-public.json').write_text(json.dumps(r,indent=2));print(r)
