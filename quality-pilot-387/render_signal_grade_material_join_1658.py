"""Keep measured lower grade geometry while giving it the same
source-informed strip-class material as its adjacent new floor.
Explicitly inferred appearance where no new class texture is supported."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-grade-material-join-actual-1658';O.mkdir(exist_ok=True);s=bpy.context.scene
def world(q):return Vector((float(q[0]),float(-q[2]),float(q[1])))
D=J/'signal-plaza-paving-bands-candidate';A=np.load(D/'continuous-plaza-geometry-v1-private.npz');q=json.load(open(D/'continuous-plaza-geometry-v1-public.json'));orig=np.array(q['originXZ']);S=np.array(q['directionS_XZ']);T=np.array(q['directionT_XZ']);R=q['candidateRectanglesST'];st=A['ST'][A['F']].reshape(-1,2);uv=A['UV'].reshape(-1,2);coef=np.linalg.lstsq(np.c_[st,np.ones(len(st))],uv,rcond=None)[0]
x=np.load(J/'signal-local-grade-candidate/local-grade-geometry-v1-private.npz');V=x['V'];F=x['F']
lower=bpy.data.objects['1637 continuous paving bands candidate'];mat=list(lower.data.materials)
# Broad source color correction is class-specific, derived from the
# source training comparison (not an independent photometric claim).
for i,m in enumerate(mat):
 for n in m.node_tree.nodes:
  if n.type=='EMISSION':n.inputs[1].default_value=[1.17,.73,1.15][i]
def getst(v):return np.array([np.dot(v[[0,2]]-orig,S),np.dot(v[[0,2]]-orig,T)])
def clip(v,k,c,sign):
 out=[]
 if len(v)<3:return out
 for i,a in enumerate(v):
  b=v[(i+1)%len(v)];da=(getst(a)[k]-c)*sign;db=(getst(b)[k]-c)*sign;ia=da>=-1e-8;ib=db>=-1e-8
  if ia:out.append(a)
  if ia!=ib:out.append(a+(b-a)*(da/(da-db)))
 return out
def subtract(poly,b):
 rem=poly;ext=[]
 for k,c,sign in [(0,b[0],1),(0,b[1],-1),(1,b[2],1),(1,b[3],-1)]:
  out=clip(rem,k,c,-sign);rem=clip(rem,k,c,sign)
  if len(out)>=3:ext.append(out)
  if len(rem)<3:return [],[poly]
 return rem,ext
VV=[];FF=[];MM=[];U=[];ST=[];areas=[0.,0.,0.]
def fan(poly,m):
 for i in range(1,len(poly)-1):
  v=np.array([poly[0],poly[i],poly[i+1]]);a=np.linalg.norm(np.cross(v[1]-v[0],v[2]-v[0]))/2
  if a<1e-9:continue
  j=len(VV);VV.extend([tuple(world(p))for p in v]);FF.append([j,j+1,j+2]);MM.append(m);st=np.array([getst(p)for p in v]);U.extend(np.c_[st,np.ones(3)]@coef);ST.extend(st/4.8);areas[m]+=a
for f in F:
 pending=[list(V[f].astype('f8'))]
 for r in R:
  more=[]
  for poly in pending:
   inner,outer=subtract(poly,r['bounds'])
   if len(inner)>=3:fan(inner,r['material'])
   more.extend(outer)
  pending=more
 for poly in pending:fan(poly,2)
origArea=float(sum(np.linalg.norm(np.cross(V[f[1]]-V[f[0]],V[f[2]]-V[f[0]]))/2 for f in F))
me=bpy.data.meshes.new('1658 measured grade split into adjoining floor classes');me.from_pydata(VV,[],FF);me.update()
for m in mat:me.materials.append(m)
me.polygons.foreach_set('material_index',np.array(MM,'i4'));uu=me.uv_layers.new(name='Observed source atlas');uu.data.foreach_set('uv',np.array(U,'f4').ravel());uu=me.uv_layers.new(name='Physical ST repeat');uu.data.foreach_set('uv',np.array(ST,'f4').ravel());ob=bpy.data.objects['1650 bounded measured lower plaza'];ob.data=me;ob.name='1658 unchanged measured local grade, joined material classes'
# Actual geometry support validation on source hull original triangles.
s0=[]
for f in F:
 for w in ([.2,.2,.6],[.2,.6,.2],[.6,.2,.2],[.33,.33,.34]):s0.append(np.array(w)@V[f])
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();rays=[]
for q0 in s0:
 h,pt,no,i,b,_=s.ray_cast(dg,world(q0+[0,.3,0]),Vector((0,0,-1)),distance=.6);rays.append({'hit':b.name if h else None,'deltaM':float(pt.z-q0[1])if h else None})
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';s.render.resolution_x=1080;s.render.resolution_y=720;s.cycles.samples=16;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False
cases={'source65-context':(C[65],np.array([191.,-5.5,546.8]),850),'source62-context':(C[62],np.array([191.5,-4.1,518.]),720)}
r=json.load(open(J/'camera-registration-1505/journey-registered-poses-1505-private.json'))[87];cases['reserve87']=(np.array(r['candidateCameraLocalM']),np.array([191.,-5.5,546.8]),850)
rep={'oldMeasuredGradeTriangles':len(F),'newPartitionTriangles':len(FF),'originalAreaM2':origArea,'partitionAreaM2':sum(areas),'materialAreasM2':areas,'actualPriorGradeSupportRays':rays,'trainingColorEmission':[1.17,.73,1.15],'limits':'Same physical measured grade planes, texture class partition and color appearance are source-informed/inferred; class gain based on source65 training comparison. Reserve87 uses raw prior pose and is only qualitative without independent calibrated ground mask. No geometry or public route expansion.','views':[]}
(O/'grade-material-join-public.json').write_text(json.dumps(rep,indent=2))
for k,(c,t,f)in cases.items():
 cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*f/1080;s.render.filepath=str(O/(k+'.png'));start=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'id':k,'seconds':time.time()-start});(O/'grade-material-join-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-grade-material-join-1658.blend'))
