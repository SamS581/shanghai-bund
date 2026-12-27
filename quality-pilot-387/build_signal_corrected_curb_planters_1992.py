"""Source-inspired white planter row with modeled flower clusters.
Positions constrained by training source and verified model stone/road edge;
dimensions/flower variety representative, not measured object scan."""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;old=s.objects.get('1991 source-informed white curb flower planters');
if old:old.hide_render=True;old.hide_set(True)
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();rng=np.random.default_rng(1991)
m=json.load(open(O/'lower-plaza-planter-training-marks-private.json'));box=m['cropOriginalPixels'];size=m['previewSize'];uv=np.array(m['approximateBaseCenters'])*[(box[2]-box[0])/size[0],(box[3]-box[1])/size[1]]+box[:2];i=m['trainingView'];d=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@A
h=float(np.load(O/'lower-plaza-coarse-sweep-private.npz')['height']);P=C[i]+d*((h-C[i,1])/d[:,1])[:,None]
f=np.load(O/'lower-plaza-curb-fit-private.npz');F=f['axis'];N=f['normal'];up=np.array([0.,1.,0.]);F/=np.linalg.norm(F);N/=np.linalg.norm(N)
def w(v):return Vector((v[0],-v[2],v[1]))
def ground(p):
 hit,l,n,ix,o,ma=s.ray_cast(deps,w([p[0],-2.0,p[2]]),Vector((0,0,-1)),distance=9)
 if not hit or n.z<.75:return 0,None
 ob=o.evaluated_get(deps);m=ob.data.materials[ob.data.polygons[ix].material_index].name
 if any(a in m for a in ['inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land','1990 lower plaza scanned and observed dusk hybrid','1992 lower plaza inferred physical extension']):return 1,float(l.z)
 if any(a in m for a in ['mapped carriageway micro-asphalt','physically worn white road marking']):return 2,float(l.z)
 return 0,None
centers=[];shift=[];W=1.48;D=.62;start,end=f['ends'];span=np.linalg.norm(end-start);g=np.load(O/'lower-plaza-curb-taper-audit-private.npz');tgrid=g['along']*span;desired=g['desiredOffsets']
for p in P:
 # Source projection onto training-inferred curb, then physically supported
 # placement centered 0.55m landward (source curb normal is roadward).
 t=(p-start)@F
 if t<-3.5 or t>span+3.5:continue
 ti=float(np.clip(t,-3.5,span+3.5));j=int(np.argmin(np.abs(tgrid-ti)));offset=desired[j]
 if not np.isfinite(offset):continue
 base=start+F*ti+N*offset;best=None
 for a in [0,-.25,.25,-.5,.5]:
  for b in [.58,.70,.85,1.0]:
   c=base+F*a-N*b;kind,y=ground(c)
   if kind!=1:continue
   support=[ground(c+F*x+N*z) for x in [-W*.46,W*.46]for z in [-D*.44,D*.44]]
   if not all(k==1 and abs(yy-y)<.12 for k,yy in support):continue
   c[1]=y;dist=np.linalg.norm((c-p)[[0,2]])
   if any(np.linalg.norm((c-q)[[0,2]])<1.8 for q in centers):continue
   if best is None or dist<best[0]:best=(dist,c)
 if best:shift.append(best[0]);centers.append(best[1])
print('PLANTERS SUPPORTED',len(centers),flush=True);assert len(centers)>=3,'insufficient source-near model curb support'
def mat(name,rgb,rough=.6):
 m=bpy.data.materials.new('1992 corrected curb planter '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');x=np.array(rgb)/255;x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4);b.inputs['Base Color'].default_value=(*x,1);b.inputs['Roughness'].default_value=rough;return m
white=mat('white painted container',[224,221,210],.60);edge=mat('pale raised decorative rim',[235,232,221],.45);soil=mat('dark soil',[48,42,34],.94);green=[mat('foliage '+str(i),r,.8)for i,r in enumerate([[42,79,24],[57,92,37],[65,104,35],[82,121,46]])];red=[mat('flower '+str(i),r,.68)for i,r in enumerate([[160,22,36],[190,33,49],[217,47,62],[191,42,73],[147,23,45]])]
# Make one shared world-space plant row mesh, individual varied flowers.
V=[];faces=[];mi=[];mats=[white,edge,soil]+green+red
def poly(c,pts,fs,m):
 base=len(V);V.extend([w(c+F*x+N*z+up*y)for x,z,y in pts]);faces.extend([tuple(base+j for j in q)for q in fs]);mi.extend([m]*len(fs))
def box(c,lo,hi,m):
 x,z,y=lo;X,Z,Y=hi;poly(c,[(x,z,y),(X,z,y),(X,Z,y),(x,Z,y),(x,z,Y),(X,z,Y),(X,Z,Y),(x,Z,Y)],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def ring(c,rx,rz,y,ry,Rz,Y,m):
 a=[(-rx,-rz),(rx,-rz),(rx,rz),(-rx,rz)];b=[(-ry,-Rz),(ry,-Rz),(ry,Rz),(-ry,Rz)];poly(c,[(x,z,y)for x,z in a]+[(x,z,Y)for x,z in b],[(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
for c in centers:
 # Sloped outer container, layered raised edge and recessed soil.
 ring(c,.62,.25,.04,.72,.32,.47,0);ring(c,.72,.32,.47,.76,.35,.53,1);ring(c,.76,.35,.53,.69,.28,.53,1);box(c,(-.68,-.27,.45),(.68,.27,.465),2)
 for a in [-.56,.56]:
  for b in [-.23,.23]:box(c,(a-.055,b-.055,.015),(a+.055,b+.055,.06),1)
 # Shallow molded decorative panels on both long sides.
 for z in [-.286,.286]:
  for x in [-.42,0,.42]:
   box(c,(x-.16,z-.018,.18),(x+.16,z+.018,.34),1)
   box(c,(x-.135,z-.023,.20),(x+.135,z+.023,.32),0)
 # physical pointed leaves and small five-petal flower clusters.
 for j in range(230):
  x=rng.uniform(-.67,.67);z=rng.uniform(-.26,.26);y=.51+rng.uniform(.02,.16);theta=rng.uniform(0,2*np.pi);u=np.array([np.cos(theta),np.sin(theta),0]);v=np.array([-np.sin(theta),np.cos(theta),0]);a=rng.uniform(.04,.09);b=rng.uniform(.025,.05);p=np.array([x,z,y]);pts=[p-u*a,p+v*b,p+u*a,p-v*b,p+np.array([0,0,.018])];poly(c,pts,[(0,1,4),(1,2,4),(2,3,4),(3,0,4)],int(rng.integers(3,7)))
 for j in range(108):
  x=rng.uniform(-.67,.67);z=rng.uniform(-.25,.25);y=.62+rng.uniform(.0,.11);r=rng.uniform(.023,.045);p=np.array([x,z,y]);m=int(rng.integers(7,12));phase=rng.uniform(0,2*np.pi);pts=[p]
  for a in np.linspace(0,2*np.pi,10,endpoint=False)+phase:
   rad=r if len(pts)%2 else r*.62;pts.append(p+np.array([rad*np.cos(a),rad*np.sin(a),rng.uniform(-.006,.014)]))
  poly(c,pts,[(0,k+1,(k+1)%10+1)for k in range(10)],m)
mesh=bpy.data.meshes.new('1992 corrected representative curb flower planter row');mesh.from_pydata(V,[],faces);mesh.update()
for a in mats:mesh.materials.append(a)
mesh.polygons.foreach_set('material_index',np.array(mi,dtype=np.int32));ob=bpy.data.objects.new('1992 source-informed corrected white curb flower planters',mesh);s.collection.objects.link(ob)
r={'limits':'Representative white container and small red flowers as source-inspired scenery. Single training view positions adjusted to source-inferred corrected curb edge with four-point ground support; approximate dimensions and plant variety. No exact individual object scan.','sourceCount':len(P),'placedCount':len(centers),'medianShiftM':float(np.median(shift)),'maxShiftM':float(max(shift)),'planterDimensionsM':[W,D,.53],'meshFaces':len(faces)}
(O/'lower-plaza-corrected-planters-build-public.json').write_text(json.dumps(r,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-curb-planters-1992-trial.blend'))
