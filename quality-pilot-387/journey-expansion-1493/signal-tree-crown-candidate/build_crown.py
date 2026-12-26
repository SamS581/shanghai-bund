from fit_crown import *
from scipy.spatial import cKDTree
rng=np.random.default_rng(12853)
a=np.load(cc.O/'crown-samples-private.npz'); p=a['P'];sc=a['scores'];colors=a['colors'][:6].astype(float)/255
root=np.array([191.08342432206416,-4.083811583995214,547.9391036466676])
# high confidence 5 of 6 support, weaker upper tips accepted when all views of one group and >=2 of other. 
# All leaf centers drawn from this bounded color silhouette volume. Shape is inferred not per-leaf triangulation.
sel=sc[:6].sum(0)>=5
P=p[sel]; C=colors[:,sel]; S=sc[:6,sel]
good=(C[:,:,0]-C[:,:,2]>.043)&(C[:,:,1]-C[:,:,2]>.039)&(C[:,:,0]<C[:,:,1]*1.55)&(C[:,:,1]<C[:,:,0]*1.55)
C[~good]=np.nan
from warnings import catch_warnings,simplefilter
with catch_warnings():
 simplefilter('ignore'); col=np.nanmedian(C,axis=0)
col=np.where(np.isfinite(col),col,np.array([.34,.35,.13]))
print('all median source',np.median(col,axis=0),'quart',np.quantile(col,[.1,.9],axis=0))
# 0.32 m cluster cells, use strongest-supported centers within each populated cell.
cells=np.floor(P/.32).astype(int);uq,iv,ct=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
centers=[]; ix=[]
for j in np.flatnonzero(ct>=10):
 q=np.where(iv==j)[0]; c=P[q].mean(0); k=q[np.argmin(np.linalg.norm(P[q]-c,axis=1))]; centers.append(P[k]);ix.append(k)
centers=np.asarray(centers);ix=np.array(ix)
# Branch ends inferred inside measured multiview crown sectors. Separate branches at layered height and azimuth.
# To avoid dense opaque canopy, allocate 70% of cells from weighted random draws. 
n=min(340,len(centers)); cs=rng.choice(len(centers),n,replace=False,p=np.sqrt(ct[np.flatnonzero(ct>=10)])/np.sqrt(ct[np.flatnonzero(ct>=10)]).sum())
centers=centers[cs]
kdt=cKDTree(P)
V=[];F=[];M=[];UV=[]; mats=[]
def mat(name,rgb,r=.8,**extra):
 mats.append(dict(name=name,rgb=list(rgb),roughness=r,**extra));return len(mats)-1
def tri(a,b,c,m):
 if np.linalg.norm(np.cross(b-a,c-a))<1e-10:return
 i=len(V);V.extend([a,b,c]);F.append([i,i+1,i+2]);M.append(m);UV.append([[0,0],[1,0],[.5,1]])
def unit(v):return v/np.linalg.norm(v)
def cyl(a,b,ra,rb,m,n=6):
 a,b=np.array(a),np.array(b);t=unit(b-a);u=unit(np.cross(t,[0,1,0] if abs(t[1])<.95 else [1,0,0]));v=np.cross(t,u)
 for j in range(n):
  k=(j+1)%n;d0=np.cos(j*2*np.pi/n)*u+np.sin(j*2*np.pi/n)*v;d1=np.cos(k*2*np.pi/n)*u+np.sin(k*2*np.pi/n)*v
  p=a+ra*d0;q=a+ra*d1;r=b+rb*d1;s=b+rb*d0
  tri(p,q,r,m);tri(p,r,s,m)
bark=mat('inferred young-tree rough gray brown bark',[.20,.17,.12],.91)
# palette sampled appearance normalized to physical approximations; no calibrated true leaf albedo
green=[mat(f'young autumn leaf olive palette {i}',rgb,.71,observedDuskMedianSRGB=np.median(col,axis=0).tolist(),twoSided=True) for i,rgb in enumerate([[.29,.29,.084],[.38,.34,.084],[.46,.39,.099],[.34,.37,.114],[.22,.27,.077],[.52,.45,.13],[.37,.37,.12]])]
# central stem extends lower support but overlap .10 m avoids floating joint
def stem(y):
 t=(y-root[1])/4.5
 return np.array([root[0]+.12*t, y,root[2]-.07*t])
ys=np.arange(root[1]+.32,.68,.55);ys=np.r_[ys,.62];ys=np.unique(ys)
for i in range(len(ys)-1):
 r=.046*(1-(ys[i]-ys[0])/(ys[-1]-ys[0]))+.004
 rr=.046*(1-(ys[i+1]-ys[0])/(ys[-1]-ys[0]))+.002
 cyl(stem(ys[i]),stem(ys[i+1]),r,rr,bark,9)
# 8 radial sectors × 6 tiers with selected actual occupied cells. Each branch from stem to cluster mean, then to center.
rel=centers[:,[0,2]]-root[[0,2]]; az=((np.arctan2(rel[:,1],rel[:,0])+2*np.pi)%(2*np.pi)*8/(2*np.pi)).astype(int)
tier=np.floor((centers[:,1]+4.7)/.8).astype(int)
branchgroups={}
for i in range(len(centers)):branchgroups.setdefault((tier[i],az[i]),[]).append(i)
leaves=[]; leafpal=[]; branchCount=0
for key,ii in branchgroups.items():
 q=centers[ii]; end=q.mean(0); sy=max(root[1]+.30,min(end[1]-.3,.44)); b=stem(sy); elbow=b+(end-b)*.57;elbow[1]-=.13
 cyl(b,elbow,.024,.015,bark);cyl(elbow,end,.015,.008,bark);branchCount+=1
 for cen in q:
  if np.linalg.norm(cen-end)>.03:cyl(end,cen,.005,.0018,bark,5)
  neigh=kdt.query_ball_point(cen,.25)
  if not neigh:continue
  nleaf=int(rng.integers(12,24))
  for j in rng.choice(neigh,nleaf,replace=True):
   pos=P[j]+rng.uniform(-.035,.035,3)
   # Small individually modelled broad leaves; leaf morphology inferred from visible broad speckle, species unverified.
   u=unit(rng.normal(size=3));u[1]*=.67;u=unit(u);n=unit(np.cross(u,rng.normal(size=3)));v=np.cross(n,u)
   length=rng.uniform(.065,.115);width=length*rng.uniform(.45,.75)
   # lobed elongated diamond with folded midrib.
   base=pos-u*length*.5;tip=pos+u*length*.5;mid=pos+n*length*.08
   l=pos-u*.12*length+v*width*.5;r=pos-u*.12*length-v*width*.5
   l2=pos+u*.20*length+v*width*.38;r2=pos+u*.20*length-v*width*.38
   source=col[j];h=(source[0]-source[1]);bright=source.mean()
   if h>.025:mi=2 if bright>.28 else 1
   elif h<-.025:mi=3 if bright>.27 else 4
   else:mi=0 if bright<.30 else 6
   if rng.random()<.10:mi=5
   m=green[mi]
   for a,b in [(base,l),(l,l2),(l2,tip),(tip,r2),(r2,r),(r,base)]:tri(a,b,mid,m)
   leaves.append(pos);leafpal.append(m)
vv=np.array(V,'f4');ff=np.array(F,'i4');mm=np.array(M,'i2');uu=np.array(UV,'f4');area=np.linalg.norm(np.cross(vv[ff[:,1]]-vv[ff[:,0]],vv[ff[:,2]]-vv[ff[:,0]]),axis=1)/2
assert np.isfinite(vv).all() and (area>1e-9).all()
np.savez_compressed(cc.O/'young-tree-crown-geometry-v1-private.npz',V=vv,F=ff,M=mm,UV=uu)
np.savez_compressed(cc.O/'leaf-centers-private.npz',P=np.array(leaves),M=np.array(leafpal))
data={'name':'Signal Tower lower plaza; one source-constrained young autumn tree crown; branches and individual leaves inferred','pitCenterXYZ':[190.91815894251783,-6.292774264255591,547.7862969910078],'trunkTieXYZ':root.tolist(),'stemOverlapWithExistingM':.10,'highConfidenceVoxelCount':int(sel.sum()),'leafCount':len(leaves),'twigClusters':len(centers),'mainBranchGroups':branchCount,'leafLengthRangeM':[.065,.115],'crownAABBMinXYZ':vv.min(0).tolist(),'crownAABBMaxXYZ':vv.max(0).tolist(),'heightAbovePitM':float(vv[:,1].max()+6.292774264255591),'format':'V=(X,Y,Z) local, Blender=(X,-Z,Y); F triangles, per-triangle M; UV corners. Leaf materials should be two-sided, not emissive.','triangleCount':len(ff),'vertexCount':len(vv),'minTriangleAreaM2':float(area.min()),'materials':mats,'limits':'Silhouette/color support constrains crown volume but not actual leaf depth; branch architecture and inferred leaf shapes/sizes/colors are physical proxies. No broad opaque canopy. Tree species unconfirmed. Use existing separately measured trunk and tripod. Render test required.'}
(cc.O/'young-tree-crown-geometry-v1-public.json').write_text(json.dumps(data,indent=2));print(data)
