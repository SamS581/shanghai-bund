"""Recover source silhouette across explicit mesh discontinuities without changing
existing vertex positions. New connecting faces are inferred, not survey geometry."""
import json, numpy as np, cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
p=Path('quality-pilot-387/skyline-anchor');N=512
q=np.load(p/'skyline-refined-mesh.npz');s=json.load(open(p/'anchor-candidates.json'))[0];C=np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);K=np.asarray(s['intrinsicsNormalized']);a=np.asarray(Image.open(p/'skyline-refined-color.png').convert('RGBA'))[...,3]
row=np.rint((1-q['uv'][:,1])*N-.5).astype(int);col=np.rint(q['uv'][:,0]*N-.5).astype(int);D=np.zeros((N,N),'f4');D[row,col]=((q['positions']-C)@R.T)[:,2];support=D>180
dist,idx=distance_transform_edt(~support,return_indices=True);dep=D[tuple(idx)];alpha=cv2.resize(a,(N,N),interpolation=cv2.INTER_AREA)>0;ok=cv2.dilate(alpha.astype('u1'),np.ones((3,3),'u1'))>0;D=np.where(ok,dep,0)
y,x=np.mgrid[:N,:N].astype('f4');P=C+(np.stack([((x+.5)/N-K[2])/K[0],((y+.5)/N-K[3])/K[1],np.ones_like(x)],-1)@R)*D[...,None];IDs=np.arange(N*N).reshape(N,N);F=np.concatenate((np.stack([IDs[:-1,:-1],IDs[1:,:-1],IDs[:-1,1:]],-1).reshape(-1,3),np.stack([IDs[:-1,1:],IDs[1:,:-1],IDs[1:,1:]],-1).reshape(-1,3)));d=D.ravel()[F];F=F[d.min(1)>180];used=np.unique(F);lut=np.full(N*N,-1,'i4');lut[used]=np.arange(len(used));UV=np.stack([(x+.5)/N,1-(y+.5)/N],-1).reshape(-1,2)[used]
np.savez_compressed(p/'skyline-stitched-mesh.npz',positions=P.reshape(-1,3)[used].astype('f4'),triangles=lut[F].astype('i4'),uv=UV.astype('f4'))
rep={'existingTriangles':len(q['triangles']),'stitchedTriangles':len(F),'newConnectingTriangles':len(F)-len(q['triangles']),'extraDepthPixels':int((~support&alpha).sum()),'limits':'Reconnection inferred at source-depth discontinuities; original photographic alpha unchanged, including actual sky openings. Test lateral motion for stretched edge artifacts.'};(p/'stitched-report.json').write_text(json.dumps(rep,indent=2));print(rep)
