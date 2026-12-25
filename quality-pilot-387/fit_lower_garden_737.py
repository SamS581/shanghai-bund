"""Training only measured near low vegetation in the central lower garden.
Separate shrub/topiary band from lower garden land cover, fuse robust color
and position only where multiple distinct camera views agree. No foliage
surface is invented by photo projection through trees.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387');out=p/'central-garden-737';out.mkdir(exist_ok=True)
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);m=json.load(open('release382/Full-scene/scene-manifest.json'));B=m['westBorder']['nodes'];bz=np.array([q['zM'] for q in B]);bo=np.array([q['smoothOffsetM'] for q in B]);bd=np.array([q['smoothDropM'] for q in B]);road=np.array(json.load(open(p/'central-road-728/mapped-cross-sections-728-private.json')))
def ground(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -90<q['cameraLocalM'][2]<175];P=[];C=[];cam=[]
for i,q in enumerate(poses):
 id=q['id'];a=np.load(Path('capture/depth')/(id+'.npz'));h,w=a['shape'];v,u=np.divmod(a['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=ray@np.array(q['rotationCameraToWorld']).T*a['depth'][:,None]+q['cameraLocalM']
 L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));V=np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1);U=np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1);l=L[V,U]
 z=X[:,2];x=X[:,0];y=X[:,1];b=np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo);lo=ground(x,z)-np.interp(z,bz,bd);eastRoad=np.interp(z,road[:,0],road[:,2]);sel=np.isin(l,[8,9])&(a['agree']>=1)&(z>-40)&(z<140)&(x<b+1.0)&(x>eastRoad+1.2)&(y>lo-.4)&(y<lo+2.0)&(a['depth']<30)
 if not sel.any():continue
 I=np.array(Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB'));vv=np.clip(((v[sel]+.5)/h*I.shape[0]).astype(int),0,I.shape[0]-1);uu=np.clip(((u[sel]+.5)/w*I.shape[1]).astype(int),0,I.shape[1]-1)
 P.append(X[sel]);C.append(I[vv,uu]);cam.append(np.full(sel.sum(),i,'i4'))
P=np.concatenate(P);C=np.concatenate(C);cam=np.concatenate(cam);print('raw low vegetation depth',len(P),flush=True)
step=.35;v=np.floor(P[:,[0,2]]/step).astype('i4');cells,inv=np.unique(v,axis=0,return_inverse=True);n=np.bincount(inv);order=np.argsort(inv);s=np.r_[0,np.cumsum(n)];rows=[]
for j,c in enumerate(cells):
 ids=order[s[j]:s[j+1]];support=len(np.unique(cam[ids]))
 if support<3:continue
 med=np.median(P[ids],0);rgb=np.median(C[ids],0);spread=np.percentile(P[ids,1],[10,90])
 rows.append([*med,*rgb,support,*spread])
R=np.array(rows);np.savez_compressed(out/'low-vegetation-737-private.npz',rawPoints=P.astype('f4'),rawRGB=C,rawSource=cam,cellRecords=R)
# Metric plot of actual measured vegetation cells, not a render.
if len(R):
 x0=-28.;x1=33.;z0=-40.;z1=140.;W=int((x1-x0)/step);H=int((z1-z0)/step);rgb=np.zeros((H,W,3),'u1')+22
 for row in R:
  x,y,z=row[:3];a=int((x-x0)/step);b=int((z-z0)/step)
  if 0<=a<W and 0<=b<H:rgb[b,a]=np.clip(row[3:6],0,255).astype('u1')
 for z in np.arange(z0,z1,step):
  r=int((z-z0)/step);b=np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo);a=int((b-x0)/step)
  if 0<=r<H and 0<=a<W:rgb[r,a]=[100,100,100]
 Image.fromarray(rgb).resize((W*2,H*2)).save(out/'observed-low-vegetation-map-private.png')
rep={'trainingCameras':len(poses),'rawLowVegetationDepthSamples':len(P),'independentSupportedHorizontalCells':len(R),'cellPitchM':step,'observedCellAreaM2':float(len(R)*step**2),'medianIndependentCameras':float(np.median(R[:,6])) if len(R) else None,'limits':'Labeled actual low vegetation/terrain, 3-view horizontal cell support. Source dusk RGB is observed radiance, not intrinsic albedo or a complete garden plan. Trunk/canopy geometry excluded by height. No holdouts used.'};(out/'fit-report-737-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
