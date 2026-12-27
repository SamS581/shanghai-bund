"""Representative CC0 blue city bus with source-inspired road placement.
Single training-view near roof edge constrains size/direction; road contact
and vacant footprint verified on actual scene. No vehicle operation."""
import bpy,numpy as np,math,json
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();marks=json.load(open(O/'lower-plaza-blue-bus-training-marks-private.json'));i=marks['trainingView'];box=marks['cropOriginalPixels'];size=marks['previewSize'];uv=np.array(marks['nearRoofEdgeEndpoints'])*[(box[2]-box[0])/size[0],(box[3]-box[1])/size[1]]+box[:2];d=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(2)]@A
def w(v):return Vector((v[0],-v[2],v[1]))
up=np.array([0.,1.,0.]);W=2.48;H=3.12
def road(x,z):
 start=w([x,-1.2,z]);hit,g,n,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=9)
 if not hit or n.z<.72:return None
 ob=o.evaluated_get(deps);m=ob.data.materials[ob.data.polygons[ix].material_index].name
 if not any(k in m for k in ['mapped carriageway micro-asphalt','physically worn white road marking']):return None
 return float(g.z)
# Fit edge against actual road grade with conservative assumed vehicle height.
h=-5.7;axis=None
for k in range(3):
 p=C[i]+d*((h+H-C[i,1])/d[:,1])[:,None];F=p[1]-p[0];L=float(np.linalg.norm(F));F[1]=0;F/=np.linalg.norm(F);R=np.cross(F,up);R/=np.linalg.norm(R);ctr=p.mean(0);side=np.sign((C[i]-ctr)@R);ctr-=R*side*(W*.42);new=road(ctr[0],ctr[2]);
 if new is not None:h=new
ctr[1]=h;L=float(np.clip(L,7.5,10.8));chosen=None
# Preserve all original traffic; no clipping a partial existing car.
# Find vacant source-near road footprint with 15 vertical rays.
for a,b in sorted([(a,b)for a in [-1.5,-.75,0,.75,1.5]for b in [-1,-.5,0,.5,1]],key=lambda p:abs(p[0])+abs(p[1])):
 c=ctr+a*F+b*R;test=[]
 for x in np.linspace(-L*.46,L*.46,5):
  for y in [-W*.42,0,W*.42]:
   p=c+F*x+R*y;g=road(p[0],p[2])
   if g is not None:test.append((x,y,g))
 if len(test)<15:continue
 P=np.array(test);fit=np.linalg.lstsq(np.c_[P[:,:2],np.ones(len(P))],P[:,2],rcond=None)[0];pred=np.c_[P[:,:2],np.ones(len(P))]@fit
 if np.max(np.abs(pred-P[:,2]))>.14:continue
 c[1]=fit[2];chosen=(c,fit,a,b);break
if chosen is None:raise RuntimeError('No source-near completely vacant roadway footprint')
ctr,fit,a,b=chosen
path=Path.cwd()/'quality-pilot-387/cc0-tree-assets-1988/mint-city-transit-bus.glb';prior=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=str(path));new=[o for o in bpy.data.objects if o not in prior and o.type=='MESH'];assert len(new)==1
o=new[0];o.name='1991 CC0 representative blue transit bus';P=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);lo=P.min(0);hi=P.max(0);dim=hi-lo;mid=(lo+hi)/2
# Asset front direction -Y; physical contact uses fitted grade in each axis.
# Preserve same visual body, no engineering model.
forward=F+up*fit[0];right=R+up*fit[1]
M=np.column_stack([np.array(w(right))*W/dim[0],-np.array(w(forward))*L/dim[1],np.array(w(up))*H/dim[2]])
origin=np.array(w(ctr))-M@np.array([mid[0],mid[1],lo[2]])
T=Matrix.Identity(4)
for x in range(3):
 for y in range(3):T[x][y]=M[x,y]
 T[x][3]=origin[x]
o.matrix_world=T@o.matrix_world
# deepen blue panels, preserve dark glazing and white/gray trim.
for m in o.data.materials:
 n=m.node_tree.nodes;l=m.node_tree.links;b=next(x for x in n if x.type=='BSDF_PRINCIPLED');src=b.inputs['Base Color'].links[0].from_socket
 sep=n.new('ShaderNodeSeparateColor');l.new(src,sep.inputs[0]);sub=n.new('ShaderNodeMath');sub.operation='SUBTRACT';l.new(sep.outputs['Blue'],sub.inputs[0]);l.new(sep.outputs['Red'],sub.inputs[1]);ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.035;ramp.color_ramp.elements[1].position=.24;l.new(sub.outputs[0],ramp.inputs[0]);mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[2].default_value=(.38,.65,.86,1);l.new(ramp.outputs[0],mul.inputs[0]);l.new(src,mul.inputs[1]);l.new(mul.outputs[0],b.inputs['Base Color'])
bpy.context.view_layer.update();rep={'limits':'Representative static low-floor city bus, generated CC0 asset not exact vehicle. Single source training roof edge, approximate height, verified vacant modeled road footprint, fitted local grade. No actual vehicle operation.','source':'https://mint.gg/free-3d-models/city-transit-bus','license':'CC0','dimensionsM':[L,W,H],'vacantRoadFootprintRays':15,'sourcePlacementShiftM':float(np.hypot(a,b)),'gradeSlopeMagnitude':float(np.linalg.norm(fit[:2])),'triangles':len(o.data.polygons)}
(O/'lower-plaza-blue-transit-build-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-visitors-bluebus-1991-trial.blend'))
