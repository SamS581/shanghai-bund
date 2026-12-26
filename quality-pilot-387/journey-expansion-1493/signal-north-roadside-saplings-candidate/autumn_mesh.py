"""Strictly bounded procedural autumn foliage for supported 0.50m occupancy.
No new occupancy, roots or trunks. Source appearance-derived colors, not botanical identity.
"""
from pathlib import Path
import numpy as np,json
from scipy.ndimage import label,gaussian_filter,distance_transform_edt
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
D=Path(__file__).resolve().parent;Q=np.load(D/'autumn-supported-voxels-private.npz');P=Q['P'];dx=float(Q['spacingM']);votes=Q['votes'];lo=P.min(0);idx=np.rint((P-lo)/dx).astype(int);shape=idx.max(0)+1
occ=np.zeros(shape,bool);occ[tuple(idx.T)]=True;strict=np.zeros(shape,bool);strict[tuple(idx[votes>=4].T)]=True
lab,nc=label(occ);ids=lab[tuple(idx.T)]
color=json.load(open(D/'autumn-supported-canopy-public.json'))['colors']
def linear(x):
 x=np.asarray(x)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
# Warm leaf color from actual source. Source illumination is unknown, moderate dusk compensation.
base=np.maximum(linear(color['medianSRGB'])*1.30,[.02,.01,.003])
palette=[[.56,.65,.66],[.78,.87,.74],[.95,.94,.83],[1,1,1],[1.14,1.10,1.15],[1.38,1.17,.78],[1.32,.91,.55],[.75,1.20,.82]]
materials=[dict(name='autumn foliage '+str(i),rgb=np.clip(base*q,0,1).tolist(),roughness=.78+.025*(i%3),metallic=0)for i,q in enumerate(palette)]
rng=np.random.default_rng(862)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def check(Q,grid):
 k=np.floor((Q-lo+dx/2)/dx).astype(int);ok=np.all((k>=0)&(k<np.array(shape)),axis=-1);out=np.zeros(ok.shape,bool);j=k[ok];out[ok]=grid[tuple(j.T)];return out
def surface_save(name,V,F,M,uv=None):
 V=np.asarray(V,np.float32);F=np.asarray(F,np.int32);M=np.asarray(M,np.int16)
 a=V[F];area=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)/2
 if uv is None:uv=a[:,:,[0,2]]/.35
 np.savez_compressed(D/name,V=V,F=F,M=M,UV=uv)
 return {'vertices':len(V),'triangles':len(F),'degenerateBelow1e-9M2':int(np.sum(area<1e-9)),'surfaceAreaM2':float(area.sum()),'allVerticesInAccepted':bool(check(V,occ).all()),'boundsXYZ':[V.min(0).tolist(),V.max(0).tolist()]}
# Moderate broadleaf cluster estimate, denser near observed surface but not identical regular per-voxel balls.
# 40,000 leaves total, 4 triangles each, individual 3–8cm long leaves, no observed species claim.
ocset=set(map(tuple,idx.tolist()));neigh=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
exp=np.array([sum(tuple(a+b)not in ocset for b in neigh)for a in idx])
weights=np.where(exp>0,1+.42*exp,.25)*(.78+.05*votes)
N=40000;j=rng.choice(len(P),size=N,p=weights/weights.sum())
center=P[j]+rng.uniform(-.195,.195,(N,3));L=rng.uniform(.030,.081,N);W=L*rng.uniform(.40,.66,N)
normal=unit(rng.normal(size=(N,3))+np.array([0,.34,0]));u=unit(np.cross(normal,np.tile([0,1.,0],(N,1))));w=np.cross(normal,u);phi=rng.uniform(0,2*np.pi,N);a=u*np.cos(phi[:,None])+w*np.sin(phi[:,None]);b=np.cross(normal,a);fold=rng.uniform(.002,.009,N)
leafv=np.stack([center-a*L[:,None]*.52,center+b*W[:,None]*.45,center+a*L[:,None]*.52,center-b*W[:,None]*.45,center+normal*fold[:,None]],1)
leafv=np.clip(leafv,P[j,None]-dx*.498,P[j,None]+dx*.498)
leafm=rng.choice(len(materials),N,p=[.10,.13,.16,.20,.15,.12,.08,.06])
lface=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
luv=np.array([[0,.5],[.5,1],[1,.5],[.5,0],[.5,.5]],np.float32)
leafaudit={}
for g in range(1,nc+1):
 k=ids[j]==g;v=leafv[k];m=np.repeat(leafm[k],4);f=(np.arange(len(v))[:,None,None]*5+lface[None]).reshape(-1,3).astype(np.int32);uv=np.tile(luv[lface],(len(v),1,1))
 a=surface_save(f'autumn-leaves-component{g}-unselected.npz',v.reshape(-1,3),f,m,uv);a['leaves']=len(v);a['ownVoxelVertexContainment']=bool(np.max(np.abs(v-P[j[k],None]))<dx/2);leafaudit[str(g)]=a
# Continuous smooth inner opacity core, intentionally smaller than accepted volume and based ≥4 masks.
# Do not merge separate clusters. Noise perturbations applied within signed distance support.
sp=dx/5;pad=10;origin=lo-dx/2+sp/2-pad*sp
def hi(a):return np.pad(np.repeat(np.repeat(np.repeat(a,5,0),5,1),5,2),pad)
H=hi(occ);H4=hi(strict);dims=H.shape
occ_s=gaussian_filter(H4.astype(np.float32),sigma=.19/sp);field=occ_s-.50
n1=gaussian_filter(rng.normal(size=dims).astype(np.float32),sigma=.15/sp);n2=gaussian_filter(rng.normal(size=dims).astype(np.float32),sigma=.06/sp)
field+=.055*np.clip(n1/max(n1.std(),1e-5),-2.5,2.5)+.018*np.clip(n2/max(n2.std(),1e-5),-2.5,2.5)
sd=(distance_transform_edt(H)-distance_transform_edt(~H)).astype(np.float32)*sp
sd4=(distance_transform_edt(H4)-distance_transform_edt(~H4)).astype(np.float32)*sp
field=np.minimum(field,(sd-.167)/.50);field=np.minimum(field,(sd4-.115)/.50)
# Additional shrink for autumn sparse leaves: 0.50 threshold already reduces edges. Core entirely inside strict union.
im=vtk.vtkImageData();im.SetDimensions(*dims);im.SetSpacing(sp,sp,sp);im.SetOrigin(*origin);im.GetPointData().SetScalars(numpy_to_vtk(field.ravel(order='F'),deep=True,array_type=vtk.VTK_FLOAT))
con=vtk.vtkFlyingEdges3D();con.SetInputData(im);con.SetValue(0,0);con.ComputeNormalsOff();con.Update();o=con.GetOutput()
V=vtk_to_numpy(o.GetPoints().GetData()).astype(np.float32);F=vtk_to_numpy(o.GetPolys().GetData()).reshape(-1,4)[:,1:].astype(np.int32)
fp=V[F];valid=check(fp,occ).all(1)&check(fp.mean(1),occ)
for a,b in [(0,1),(1,2),(2,0)]:
 for t in [.25,.5,.75]:valid&=check(fp[:,a]*(1-t)+fp[:,b]*t,occ)
for a in [.2,.4,.6]:
 for b in [.2,.4,.6]:
  if a+b<.999:valid&=check(fp[:,0]*a+fp[:,1]*b+fp[:,2]*(1-a-b),occ)
rej=int((~valid).sum());F=F[valid];fp=fp[valid];mid=fp.mean(1)
k=np.floor((mid-lo+dx/2)/dx).astype(int);g=lab[tuple(k.T)]
# lower-core leaf color variation darkens inner opacity; broad mottled hue not grid-aligned.
noise=(np.sin(mid[:,0]*2.31+mid[:,2]*1.77)+np.sin(mid[:,1]*3.03-mid[:,2]*1.91)+np.sin(mid[:,0]*1.47+mid[:,1]*2.67))/3
M=np.clip(np.floor((noise+1)*2),0,4).astype(np.int16)
coreaudit={}
for i in range(1,nc+1):
 f=F[g==i];m=M[g==i]
 if not len(f):continue
 used=np.unique(f);rev=np.full(len(V),-1);rev[used]=np.arange(len(used));v=V[used];f=rev[f].astype(np.int32)
 q=v-v.mean(0);vol=np.sum(np.einsum('ij,ij->i',q[f[:,0]],np.cross(q[f[:,1]],q[f[:,2]])))/6
 if vol<0:f=f[:,[0,2,1]]
 a=surface_save(f'autumn-smooth-core-component{i}-unselected.npz',v,f,m);a['volumeM3']=float(abs(vol));a['acceptedVoxelVolumeM3']=float(np.sum(ids==i)*dx**3);a['allVerticesIn4ViewUnion']=bool(check(v,strict).all());coreaudit[str(i)]=a
rep={'description':'Three partially observed autumn foliage clusters. Detailed leaves inside own voxel and optional continuous smooth opacity cores inside ≥4-mask support, no trunk/ground.','sourceGeometryReport':'autumn-supported-canopy-public.json','sourceColorEvidence':color,'materials':materials,'materialNote':'Linear PBR base colors estimated from dusk median sRGB×1.3 in linear space, not observed reflectance; colors/hue variation plausible.','leafDetail':leafaudit,'leafCount':N,'leafLengthM':[float(L.min()),float(L.max())],'leafWidthM':[float(W.min()),float(W.max())],'coreDetail':coreaudit,'coreGridSpacingM':sp,'coreGaussianSigmaM':.19,'coreRejectedOutsideTriangles':rej,'coreAllTriangleChecks':'vertices, centroid, edge quarter/midpoint, interior barycentric sample containment; no unsupported face retained','limitations':'No species/trunk location claim. Existing scene duplicate audit needed before placement. Core is optional sparse occlusion approximation; actual render may show excessive solidity or unsupported floating appearance, reject if worse. Preserve each component independently; no joining.'}
(D/'autumn-physical-foliage-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
