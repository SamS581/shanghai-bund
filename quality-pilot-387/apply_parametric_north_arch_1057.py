"""Optional dusk-only solid arched crown candidate, fixed geometry and UV
color from 1056 training atlas. Trim only conflicting upper part of the
associated generic shell, preserve lower body and all non-dusk states.
Actual independent tests required; do not select based on outline alone."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016';d=p/'arch-1056-atlas'
r=json.load(open(p/'parametric-arch-1049-public.json'))['parameters']
C0=np.array([r['centerX'],r['baseY'],r['centerZ']]);w,h,dep=r['width'],r['archHeight'],r['depth'];yaw=np.deg2rad(r['yawDegrees']);a=np.array([np.cos(yaw),0,np.sin(yaw)]);b=np.array([-np.sin(yaw),0,np.cos(yaw)]);up=np.array([0,1,0]);shape=r['archProfileExponent']
theta=np.linspace(-np.pi/2,np.pi/2,23);U=(w/2)*np.sin(theta);Y=h*np.cos(theta)**shape
V=C0+U[:,None]*a+Y[:,None]*up;V=np.concatenate([V-dep/2*b,V+dep/2*b]);N=len(theta)
F=[tuple(range(N-1,-1,-1)),tuple(range(N,2*N))]
for i in range(N-1):F.append((i,i+1,N+i+1,N+i))
F.append((0,N,2*N-1,N-1))
M=bpy.data.meshes.new('1057 solid native northern crown');M.from_pydata((V[:,[0,2,1]]*[1,-1,1]).tolist(),[],F);M.update();o=bpy.data.objects.new('1057 solid arched north crown candidate',M);bpy.context.collection.objects.link(o)
def mat(name,img=None):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.4;bs.inputs['Metallic'].default_value=.17
 # Approximate dark rose-tinted glass with structural horizontal bands.
 pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(pos.outputs['Position'],sep.inputs[0])
 phase=n.new('ShaderNodeMath');phase.operation='MULTIPLY';phase.inputs[1].default_value=2*math.pi/3.15;l.new(sep.outputs['Z'],phase.inputs[0]);sine=n.new('ShaderNodeMath');sine.operation='SINE';l.new(phase.outputs[0],sine.inputs[0]);f=n.new('ShaderNodeMath');f.operation='GREATER_THAN';f.inputs[1].default_value=.55;l.new(sine.outputs[0],f.inputs[0])
 mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.13,.095,.075,1);mix.inputs[2].default_value=(.25,.21,.16,1);l.new(f.outputs[0],mix.inputs[0]);l.new(mix.outputs[0],bs.inputs['Base Color'])
 if img:
  uv=n.new('ShaderNodeUVMap');uv.uv_map='1057 UV';t=n.new('ShaderNodeTexImage');t.extension='CLIP';t.image=bpy.data.images.load(str(d/img),check_existing=True);l.new(uv.outputs[0],t.inputs[0])
  alpha=n.new('ShaderNodeMath');alpha.operation='MULTIPLY';alpha.inputs[1].default_value=.91;l.new(t.outputs['Alpha'],alpha.inputs[0]);em=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],em.inputs['Color']);m0=n.new('ShaderNodeMixShader');l.new(alpha.outputs[0],m0.inputs[0]);l.new(bs.outputs[0],m0.inputs[1]);l.new(em.outputs[0],m0.inputs[2]);l.new(m0.outputs[0],n.get('Material Output').inputs[0])
 return m
fallback=mat('1057 inferred dark glass rear');front=mat('1057 observed front dusk','front-1056-rgba-private.png');curve=mat('1057 observed curved side dusk','curve-1056-rgba-private.png')
M.materials.append(fallback);M.materials.append(front);M.materials.append(curve);uv=M.uv_layers.new(name='1057 UV')
for poly in M.polygons:
 if poly.index==0 or poly.index==len(F)-1:poly.material_index=0
 elif poly.index==1:
  poly.material_index=1
  for j,li in enumerate(poly.loop_indices):
   k=M.loops[li].vertex_index%N;uv.data[li].uv=(float(U[k]/w+.5),float(Y[k]/h))
 else:
  poly.material_index=2
  for j,li in enumerate(poly.loop_indices):
   vi=M.loops[li].vertex_index;k=vi%N;uv.data[li].uv=(k/(N-1),1.0 if vi>=N else 0.0)
# Truncate only the existing overlapping generic upper volume; maintain
# lower body vertex positions and retain original coordinate bytes for
# reversible mode isolation. Another smaller adjacent mapped mesh untouched.
old=bpy.data.objects['solid north context 293504473'];Mw=old.matrix_world.copy();inv=Mw.inverted();old.data=old.data.copy()
coords=np.asarray([v.co[:] for v in old.data.vertices],dtype='f4');nextCoords=coords.copy();changed=0
for i,v in enumerate(old.data.vertices):
 W=Mw@v.co
 if W.z>r['baseY']+.03:
  W.z=r['baseY']-.035;nextCoords[i]=inv@W;changed+=1
assert changed>0,changed
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);enabled=mode=='dusk'
 old.data.vertices.foreach_set('co',(nextCoords if enabled else coords).ravel());old.data.update()
 o.hide_render=not enabled;o.hide_viewport=not enabled
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'arch-1057-scene-public.json').write_text(json.dumps({'genericObject':old.name,'clampedVertices':changed,'crownVertices':len(V),'faces':len(F),'baseY':r['baseY'],'topY':r['baseY']+h,'mode':'dusk-only','limits':'Fixed approximate parametric shape, source-based color; lower body preserved, unseen surfaces estimated; independent render tests pending. Not selected for final scene.'},indent=2))
print('1057 candidate arch',len(V),'shell clamped vertices',changed,flush=True)
