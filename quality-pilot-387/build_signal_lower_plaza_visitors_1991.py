"""Representative anonymous static visitors on lower plaza. Positions inferred
from nonidentifying training-view foot-point locations, with physical ground
and clearance validation. No identity reconstruction or actual pose transfer."""
import bpy,numpy as np,json,math,sys
from pathlib import Path
from mathutils import Matrix,Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();rng=np.random.default_rng(1991)
def w(a):return Vector((a[0],-a[2],a[1]))
def mat(o,ix):
 ob=o.evaluated_get(deps);return ob.data.materials[ob.data.polygons[ix].material_index].name
def supported(x,z):
 h=[]
 for dx,dz in [(0,0),(.18,0),(-.18,0),(0,.18),(0,-.18)]:
  hit,l,n,ix,o,ma=s.ray_cast(deps,w([x+dx,-2.7,z+dz]),Vector((0,0,-1)),distance=8)
  if not hit or n.z<.80:return None
  if not any(v in mat(o,ix)for v in ['inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land','1990 lower plaza scanned and observed dusk hybrid']):return None
  h.append(float(l.z))
 if np.ptp(h)>.12:return None
 return h[0]
# existing licensed/authorized anonymous mesh library already in current scene.
# No fetch of new identifiable person data. Use only originally standing models.
models=[];existing=[]
# Existing visible crowd is instanced from a hidden library collection.
for inst in deps.object_instances:
 o=inst.object
 if o.type!='MESH' or 'visitor' not in o.name.lower():continue
 P=np.array([inst.matrix_world@Vector(v)for v in o.bound_box]);lo=P.min(0);hi=P.max(0);center=(lo+hi)/2
 existing.append(np.array([center[0],lo[2],-center[1]]))
for o in bpy.data.objects:
 if o.type!='MESH' or 'visitor' not in o.name.lower() or 'HSRD' not in o.name:continue
 P=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);lo=P.min(0);hi=P.max(0);height=hi[2]-lo[2];center=(lo+hi)/2;base=Vector((center[0],center[1],lo[2]))
 if 'seated' in o.name.lower()or not 1.35<height<1.98 or max(hi[:2]-lo[:2])>1.1:continue
 models.append((o,base,height))
models.sort(key=lambda q:(0 if 'LOD1' in q[0].name else 1,q[0].name))
assert len(models)>=3
# Approximate anonymous adult foot contacts from lower plaza training image65,
# displayed at 330×168 crop. Coordinates are private source annotations.
marks=json.load(open(O/'lower-plaza-visitor-training-marks-private.json'));feet=np.array(marks['approximateAnonymousAdultFootPoints'],float);x,y,X,Y=marks['cropOriginalPixels'];pw,ph=marks['previewSize'];uv=feet*np.array([(X-x)/pw,(Y-y)/ph])+[x,y]
rays=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@A
# Diagnostic height from coarse appearance sweep, only used for inferred
# horizontal position, then exact original scene ground always checked.
plane=float(np.load(O/'lower-plaza-coarse-sweep-private.npz')['height'])
i=int(marks['trainingView']);targets=C[i]+rays*((plane-C[i,1])/rays[:,1])[:,None]
# source contact uncertainty: test nearby unobstructed points only; keep
# same count and overall spatial spread without matching any individual's pose.
used=[];new=[];offsets=[(0,0),(.30,0),(-.30,0),(0,.3),(0,-.3),(.65,0),(-.65,0),(0,.65),(0,-.65)]
for j,(x0,y0,z0) in enumerate(targets):
 cand=None
 for dx,dz in offsets:
  x,z=x0+dx,z0+dz;h=supported(x,z)
  if h is None:continue
  p=np.array([x,h,z])
  if any(np.linalg.norm(p[[0,2]]-a[[0,2]])<.85 for a in used+existing):continue
  # Validate unobstructed body clearance in 8 horizontal directions,
  # ignore ground/vertical texture overlays below knee. No crossing rail.
  center=w([x,h+.9,z]);clear=True
  for a in np.linspace(0,2*np.pi,8,endpoint=False):
   v=Vector((math.cos(a),math.sin(a),0));hit,l,n,ix,o,ma=s.ray_cast(deps,center,v,distance=.40)
   if hit:clear=False;break
  if not clear:continue
  cand=p;break
 if cand is None:continue
 o,base,height=models[(j*7+2)%len(models)];name=f'1991 lower plaza anonymous representative visitor {j+1:02d}';ob=bpy.data.objects.new(name,o.data);s.collection.objects.link(ob);yaw=float(rng.uniform(-math.pi,math.pi));ob.matrix_world=Matrix.Translation(w(cand+np.array([0,.015,0])))@Matrix.Rotation(yaw,4,'Z')@Matrix.Translation(-base)@o.matrix_world
 used.append(cand);new.append(ob)
 print('POINT SUPPORTED',j+1,flush=True)
assert len(new)>=3,'not enough safe source-inspired lower plaza visitors'
bpy.context.view_layer.update();rec={'limits':'Representative static adults using existing anonymous visitor meshes, no source identities or exact poses. Training foot-contact positions approximate; exact model ground support and horizontal clearance required. Not yet animated.','sourceInferredCount':len(feet),'placedCount':len(new),'libraryCandidates':len(models),'groundRaysEach':5,'clearanceRadiusM':.4,'minimumSpacingM':.85}
(O/'lower-plaza-visitors-build-public.json').write_text(json.dumps(rec,indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-visitors-1991-trial.blend'))
