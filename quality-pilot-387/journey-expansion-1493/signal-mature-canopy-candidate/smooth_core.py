"""GP core entirely inside CP858 accepted occupancy (or stricter ≥4-camera union).
Smoothing with support-limited signed field and independent containment audit.
"""
from pathlib import Path
import numpy as np,json,vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from scipy.ndimage import gaussian_filter,distance_transform_edt,label
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent
Q=np.load(D/'mature-canopy-supported-voxels-private.npz');P=Q['P'];dx=float(Q['spacingM']);votes=Q['votes'];lo=P.min(0);idx=np.rint((P-lo)/dx).astype(int);shape=idx.max(0)+1;occ=np.zeros(shape,bool);occ[tuple(idx.T)]=True;strict=np.zeros(shape,bool);strict[tuple(idx[votes>=4].T)]=True
lab,nc=label(occ)
spacing=dx/5
# Cell-centered high-res coordinates, aligned exactly within old voxels. Extra margin outside grid.
pad=10;origin=lo-dx/2+spacing/2-pad*spacing
hi_occ=np.pad(np.repeat(np.repeat(np.repeat(occ,5,axis=0),5,axis=1),5,axis=2),pad)
hi_strict=np.pad(np.repeat(np.repeat(np.repeat(strict,5,axis=0),5,axis=1),5,axis=2),pad)
dims=hi_occ.shape
print('grid',dims,'samples',hi_occ.size)
# Smoothed occupancy eliminates horizontal per-cell stripes. Add deterministic correlated noise,
# moderate multiscale boundary waviness (~0.08–0.18m), no shape extension beyond original voxels.
occ_s=gaussian_filter(hi_strict.astype(np.float32),sigma=.32/spacing)
field=occ_s-.46
rng=np.random.default_rng(858)
noise1=gaussian_filter(rng.normal(size=dims).astype(np.float32),sigma=.23/spacing)
noise2=gaussian_filter(rng.normal(size=dims).astype(np.float32),sigma=.08/spacing)
noise1/=max(noise1.std(),1e-5);noise2/=max(noise2.std(),1e-5)
field+=.045*np.clip(noise1,-2.5,2.5)+.015*np.clip(noise2,-2.5,2.5)
# Positive field only inside support and away from unsupported edge; stricter region interior weighted.
# EDT center distance clearance ensures all triangles fall inside support despite linear contour interpolation.
sd=(distance_transform_edt(hi_occ)-distance_transform_edt(~hi_occ)).astype(np.float32)*spacing
sd4=(distance_transform_edt(hi_strict)-distance_transform_edt(~hi_strict)).astype(np.float32)*spacing
field=np.minimum(field,(sd-.22)/(.65))
field=np.minimum(field,(sd4-.13)/(.65))
def surface(f):
 img=vtk.vtkImageData();img.SetDimensions(*dims);img.SetSpacing(spacing,spacing,spacing);img.SetOrigin(*origin)
 arr=numpy_to_vtk(f.ravel(order='F'),deep=True,array_type=vtk.VTK_FLOAT);img.GetPointData().SetScalars(arr)
 con=vtk.vtkFlyingEdges3D();con.SetInputData(img);con.SetValue(0,0);con.ComputeNormalsOff();con.Update()
 out=con.GetOutput();v=vtk_to_numpy(out.GetPoints().GetData()).astype(np.float32);p=vtk_to_numpy(out.GetPolys().GetData()).reshape(-1,4);assert np.all(p[:,0]==3)
 return v,p[:,1:].astype(np.int32)
V,F=surface(field)
def check(Q,grid):
 k=np.floor((Q-lo+dx/2)/dx).astype(int)
 inside=np.all((k>=0)&(k<np.array(shape)),axis=-1)
 ok=np.zeros(k.shape[:-1],bool);j=k[inside];ok[inside]=grid[tuple(j.T)]
 return ok
# check vertices, centroids, all edge midpoints, quarter points; reject any face with outside samples.
facep=V[F]
valid=check(facep,occ).all(1)&check(facep.mean(1),occ)
for a,b in [(0,1),(1,2),(2,0)]:
 for t in [.25,.5,.75]:valid&=check(facep[:,a]*(1-t)+facep[:,b]*t,occ)
for a in [.2,.4,.6]:
 for b in [.2,.4,.6]:
  if a+b<.999:valid&=check(facep[:,0]*a+facep[:,1]*b+facep[:,2]*(1-a-b),occ)
rejected=int((~valid).sum());F=F[valid];facep=facep[valid]
# components separately from original voxel graph; no connection between support groups.
mid=facep.mean(1);kk=np.floor((mid-lo+dx/2)/dx).astype(int);groups=lab[tuple(kk.T)]
ar=np.linalg.norm(np.cross(facep[:,1]-facep[:,0],facep[:,2]-facep[:,0]),axis=1)/2
print('faces',len(F),'rejected',rejected,'degenerate',np.sum(ar<1e-9))
material=np.asarray([0,1,2,3,4,5,6])
# slowly varying modulation across shape, rather than per-triangle color checker/grid.
noise=(np.sin(mid[:,0]*1.31+mid[:,2]*.77)+np.sin(mid[:,1]*2.03-mid[:,2]*.91)+np.sin(mid[:,0]*.47+mid[:,1]*1.67))/3
M=np.clip(np.floor((noise+1)*2.6+1),0,6).astype(np.int16)
outputs={}
for g in range(1,nc+1):
 f=F[groups==g];mt=M[groups==g];used=np.unique(f);rev=np.full(len(V),-1);rev[used]=np.arange(len(used))
 v=V[used];f=rev[f].astype(np.int32)
 np.savez_compressed(D/f'mature-canopy-smooth-core-component{g}-unselected.npz',V=v,F=f,M=mt,UV=v[f][:,:,[0,2]]/.5)
 q=P[lab[tuple(idx.T)]==g];vol=np.sum(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])))/6
 output={'voxels':len(q),'vertices':len(v),'triangles':len(f),'allVerticesInAccepted':bool(check(v,occ).all()),'verticesIn4ViewFraction':float(check(v,strict).mean()),'boundsXYZ':[v.min(0).tolist(),v.max(0).tolist()],'coreMeshApproxVolumeM3':float(abs(vol)),'acceptedVoxelVolumeM3':len(q)*dx**3}
 outputs[str(g)]=output
# report surface volume and support. VTK winding sign may vary; correct each component if negative.
for g in outputs:
 fn=D/f'mature-canopy-smooth-core-component{g}-unselected.npz';a=np.load(fn);v=a['V'];f=a['F'];m=a['M'];UV=a['UV'];vv=v-v.mean(0);vol=np.sum(np.einsum('ij,ij->i',vv[f[:,0]],np.cross(vv[f[:,1]],vv[f[:,2]])))/6
 if vol<0:np.savez_compressed(fn,V=v,F=f[:,[0,2,1]],M=m,UV=UV[:,[0,2,1]])
rep={'description':'Continuous irregular opacity core generated from CP858 accepted voxel union using 0.14m field/VTK flying edges, Gaussian smooth and correlated noise; no full crown or trunk extension.', 'gridSpacingM':spacing,'fieldGridDims':dims,'gaussianSigmaM':.32,'surfaceClearanceM':.22,'fourViewClearanceM':.13,'rejectedTrianglesOutsideAccepted':rejected,'degenerateTriangles':int(np.sum(ar<1e-9)),'components':outputs,'fieldPositiveSamples':int((field>0).sum()),'estimatedFieldVolumeM3':float((field>0).sum()*spacing**3),'originalAcceptedVoxelVolumeM3':float(len(P)*dx**3),'materialTable':'same material indices 0..6 from mature-canopy-detail-public.json; retain independent outer leaf geometry','limitations':'This is inferred continuous foliage opacity only inside observed occupancy, not a measured botanical surface. It does not bridge disconnected groups or close gaps beyond support. No roots/stems. Surface vertex, centroid, edge-quarter and interior samples verified; shape margin ensures no unsupported expansion.'}
(D/'mature-canopy-smooth-core-public.json').write_text(json.dumps(rep,indent=2));print(rep)
