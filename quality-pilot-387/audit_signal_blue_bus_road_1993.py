"""Source-constrained static blue transit placement audit, corrected road.
Ground-only BVH identifies actual model roadway despite generic traffic;
separate instance bounds detect replaceable proxy cars. No scene mutation."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();mark=json.load(open(O/'lower-plaza-blue-bus-training-marks-private.json'));i=mark['trainingView'];box=mark['cropOriginalPixels'];size=mark['previewSize'];uv=np.array(mark['nearRoofEdgeEndpoints'])*[(box[2]-box[0])/size[0],(box[3]-box[1])/size[1]]+box[:2];d=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(2)]@A
f=np.load(O/'lower-plaza-curb-fit-private.npz');F0=f['axis'];N=f['normal'];p0=f['ends'][0];up=np.array([0.,1.,0.]);W=2.48;H=3.28
def w(v):return Vector((v[0],-v[2],v[1]))
def kind(m):
 if not m:return 0
 if any(a in m for a in ['mapped carriageway micro-asphalt','physically worn white road marking']):return 2
 if any(a in m for a in ['inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land','1990 lower plaza scanned and observed dusk hybrid','1992 lower plaza inferred physical extension','1992 worn curb stone']):return 1
 return 0
V=[];faces=[];labels=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render:continue
 tags=[kind(m.name if m else None)for m in o.data.materials]
 if not any(tags):continue
 me=o.evaluated_get(deps).data;me.calc_loop_triangles();base=len(V);V.extend([o.matrix_world@v.co for v in me.vertices])
 for tri in me.loop_triangles:
  k=tags[tri.material_index] if tri.material_index<len(tags)else 0
  if k:faces.append(tuple(base+j for j in tri.vertices));labels.append(k)
tree=BVHTree.FromPolygons(V,faces,all_triangles=True);labels=np.array(labels)
def road(x,z):
 l,n,ix,dist=tree.ray_cast(w([x,-1.2,z]),Vector((0,0,-1)),9)
 if l is None or n.z<.72 or labels[ix]!=2:return None
 return float(l.z)
# Actual existing traffic instance roots. Generic family-sedan/SUV meshes
# grouped by parent instancer, no user/provided photo content accessed.
groups=collections.defaultdict(list);rootobj={}
for inst in deps.object_instances:
 o=inst.object
 if o.type!='MESH':continue
 text=(o.name+' '+o.data.name).lower()
 if not any(k in text for k in ['simulated family-sedan','simulated suv','simulated hatchback','simulated taxi','730 family-sedan','730 suv','730 hatchback','representative lime coach']):continue
 root=inst.parent.original if inst.is_instance and inst.parent else o.original
 pts=np.array([inst.matrix_world@Vector(v)for v in o.bound_box]);pts=pts[:,[0,2,1]]*np.array([1,1,-1]);groups[root.name].extend(pts);rootobj[root.name]=root
G=[]
for name,points in groups.items():
 P=np.array(points);lo=P.min(0);hi=P.max(0);dim=hi-lo
 if len(P)<8:continue
 cen=(lo+hi)/2
 # Only a whole generic proxy instance can be replaced. Direct meshes or
 # source-informed coach are fixed; huge groups also fixed.
 root=rootobj[name];replaceable=(root.type=='EMPTY'and max(dim[[0,2]])<6.5 and dim[1]<3.5 and 'coach' not in name.lower())
 G.append((name,P,replaceable,dim))
print('proxy groups',len(G),[(n,b.tolist(),r)for n,p,r,b in G if np.linalg.norm(p.mean(0)[[0,2]]-p0[[0,2]])<25],flush=True)
# Iterative source roof edge to actual road grade; use inferred chassis height.
h=-6.2
for k in range(4):
 P=C[i]+d*((h+H-C[i,1])/d[:,1])[:,None];F=P[1]-P[0];L=np.linalg.norm(F);F[1]=0;F/=np.linalg.norm(F);R=np.cross(F,up);R/=np.linalg.norm(R);center=P.mean(0);near=np.sign((C[i]-center)@R);center-=R*near*(W*.42);z=road(center[0],center[2]);h=z if z is not None else h
center[1]=h;L=float(np.clip(L,8.,10.8))
# Candidate source-near shifts; require all footprint points true roadway
# beyond corrected curb and only whole generic proxy overlaps, if any.
candidates=[]
for a,b in sorted([(a,b)for a in np.arange(-2.0,2.01,.5)for b in np.arange(-1.5,2.01,.5)],key=lambda v:abs(v[0])+abs(v[1])):
 c=center+a*F+b*R;sample=[];valid=True
 for x in np.linspace(-L*.46,L*.46,5):
  for y in [-W*.44,0,W*.44]:
   p=c+F*x+R*y;h=road(p[0],p[2])
   if h is None or (p-p0)@N<.28:valid=False;break
   sample.append((x,y,h))
  if not valid:break
 if not valid:continue
 P=np.array(sample);fit=np.linalg.lstsq(np.c_[P[:,:2],np.ones(len(P))],P[:,2],rcond=None)[0]
 if np.max(np.abs(np.c_[P[:,:2],np.ones(len(P))]@fit-P[:,2]))>.18:continue
 c[1]=fit[2];over=[];blocked=False
 for name,points,replaceable,dim in G:
  z=points-c;u=z@F;v=z@R
  if u.min()>=L/2+.2 or u.max()<=-L/2-.2 or v.min()>=W/2+.15 or v.max()<=-W/2-.15 or z[:,1].max()<.12 or z[:,1].min()>H+.2:continue
  if not replaceable:blocked=True;break
  over.append(name)
 if blocked:continue
 # Check other obstructing objects at ground-to-bus height; source named
 # proxy components may be replaced as the complete instanced car only.
 obs=[];blocked=False
 for x,y,ground in sample:
  p=c+F*x+R*y;hit,l,n,ix,o,ma=s.ray_cast(deps,w([p[0],ground+H+.2,p[2]]),Vector((0,0,-1)),distance=H+.16)
  if hit and l.z>ground+.10:
   name=o.name.lower()
   if not any(k in name for k in ['730','simulated family-sedan','simulated suv','simulated hatchback','simulated taxi']):blocked=True;break
   obs.append(o.name)
 if blocked:continue
 score=float(np.hypot(a,b)+.25*len(over));candidates.append((score,c,fit,over,a,b))
print('valid source-near candidates',len(candidates),flush=True)
if not candidates:raise RuntimeError('No valid road/vehicle clearance placement')
score,c,fit,over,a,b=min(candidates,key=lambda v:v[0]);np.savez_compressed(O/'blue-transit-source-placement-private.npz',center=c,forward=F,right=R,grade=fit,dimensions=[L,W,H])
(O/'blue-transit-replace-proxies-private.json').write_text(json.dumps({'replaceWholeGenericRoots':over},indent=2));rep={'limits':'Approximate source roof geometry, actual modeled road ground; candidate can replace only whole existing generic car instances occupying source-inspired bus envelope. No exact traffic timing or survey geometry.','validCandidates':len(candidates),'approxDimensionsM':[L,W,H],'footprintRays':15,'sourceShiftM':float(np.hypot(a,b)),'genericProxyRootsToReplace':len(over)}
(O/'blue-transit-source-placement-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
