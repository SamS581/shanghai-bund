"""CC0 representative physical traffic scenery: source-calibrated size, placement, PBR tint, independent comparison."""
import bpy,numpy as np,json,time,math,bmesh
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=json.load(open(O/'local-green-bus-refined-pose-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera
up=np.array([0.,1.,0.]);F=np.array(D['frontAxisMap']);F[1]=0;F/=np.linalg.norm(F);R=np.cross(F,up);R/=np.linalg.norm(R);L=float(D['length']);W=D['width'];H=D['height']
# Source measured visible side ground points; shift physical centerline away
# from viewing camera so the near-side panel actually lands in source rays.
ctr=np.array(D['centerMap']);sign=np.sign((C[65]-ctr)@R);nearSide=int(sign) # refined pose is already physical centerline
def w(p):return Vector((p[0],-p[2],p[1]))
def world(x,y,z):return ctr+F*x+R*y+up*z
deps=bpy.context.evaluated_depsgraph_get();ground=[]
for x in [-L/2+1.51,L/2-1.58]:
 for y in [-W/2+.19,W/2-.19]:
  p=world(x,y,6);start=w(p);direction=Vector((0,0,-1));z=None;name=None
  for k in range(30):
   hit,loc,n,ix,o,ma=s.ray_cast(deps,start,direction,distance=11)
   if not hit:break
   nm=o.name.lower()
   if n.z>.72 and abs(loc.z-ctr[1])<2 and any(v in nm for v in ['road','terrain','street','asphalt','carriage','paving','floor','ground']):
    z=float(loc.z);name=o.name;break
   start=loc+direction*.015
  ground.append({'axleLocalX':x,'tireSide':y,'height':z,'object':name})
valid=[a['height']for a in ground if a['height'] is not None];assert len(valid)>=3,'insufficient road support'
ctr[1]=float(np.median(valid));print('BUS SOURCE ROAD',ground,'ctr',ctr.tolist(),'nearSide',nearSide,flush=True)
# Protect against existing simplified cars overlapping the representative
# bus volume. Operate only on semantically named traffic vehicle objects.
collision=[]
for o in list(s.objects):
 if o.type!='MESH' or o.hide_render:continue
 nm=o.name.lower()
 if not any(v in nm for v in ['vehicle','traffic','car sedan','car body','car mesh','road car','car model','roadside car','bus body','cars','sedan','hatchback','truck','taxi']):continue
 if any(v in nm for v in ['lane','asphalt','road surface','carriageway','marking','signal','light','tree']):continue
 P=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);mapP=P[:,[0,2,1]];mapP[:,2]*=-1;a=mapP-ctr;xx=a@F;yy=a@R
 if xx.min()>L/2+.30 or xx.max()<-L/2-.30 or yy.min()>W/2+.23 or yy.max()<-W/2-.23:continue
 old=o.data;new=old.copy();bm=bmesh.new();bm.from_mesh(new);kill=[]
 for face in bm.faces:
  v=o.matrix_world@face.calc_center_median();p=np.array([v.x,v.z,-v.y]);d=p-ctr
  if abs(d@F)<L/2+.26 and abs(d@R)<W/2+.22 and -.35<d[1]<3.6:kill.append(face)
 if kill:
  from bmesh import ops
  k=len(kill);ops.delete(bm,geom=kill,context='FACES_ONLY');bm.to_mesh(new);new.update();collision.append((o,old,new,k))
 bm.free()
print('TRAFFIC PROXY OVERLAP',[(o.name,k)for o,old,new,k in collision],flush=True)
# Source license CC0; representative visual coach, not a scan of the observed bus.
# GLTF source dimensions x=width, y=length, z=height in Blender, front -Y.
asset=Path.cwd()/'quality-pilot-387/cc0-tree-assets-1988/mint-coach-tour-bus.glb'
before=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=str(asset))
new=[o for o in bpy.data.objects if o not in before and o.type=='MESH']
assert len(new)==1
ob=new[0];P=np.array([ob.matrix_world@Vector(v) for v in ob.bound_box]);lo=P.min(0);hi=P.max(0);mid=(lo+hi)/2;size=hi-lo
# Preserve tire proportions as much as possible; source width measured independently.
M=np.column_stack([np.array(w(R))*W/size[0],-np.array(w(F))*L/size[1],np.array(w(up))*H/size[2]])
origin=np.array(w(ctr))-M@np.array([mid[0],mid[1],lo[2]])
T=Matrix.Identity(4)
for i in range(3):
 for j in range(3):T[i][j]=M[i,j]
 T[i][3]=origin[i]
ob.matrix_world=T@ob.matrix_world;ob.name='1989 CC0 representative lime coach mesh'
# Existing baked texture has dark glazing/rubber and pale body; smooth body-only
# chromatic tint leaves dark details unchanged. Preserve normal and roughness maps.
for m in ob.data.materials:
 n=m.node_tree.nodes;l=m.node_tree.links;bs=next(x for x in n if x.type=='BSDF_PRINCIPLED')
 old=bs.inputs['Base Color'].links[0].from_socket
 bw=n.new('ShaderNodeRGBToBW');l.new(old,bw.inputs[0]);ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.16;ramp.color_ramp.elements[1].position=.57;l.new(bw.outputs[0],ramp.inputs[0])
 tint=n.new('ShaderNodeMixRGB');tint.blend_type='MULTIPLY';l.new(ramp.outputs[0],tint.inputs[0]);l.new(old,tint.inputs[1])
 rgb=np.array([151,211,53],float)/255;rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
 tint.inputs[2].default_value=(*rgb,1);l.new(tint.outputs[0],bs.inputs['Base Color'])
for o,old,ne,k in collision:o.data=ne
bpy.context.view_layer.update()
rep={'limits':'Representative CC0 visual coach, not a scan of actual moving traffic; body tint inspired by actual photos, existing local proxy collision only. Not a driving asset.','source':'https://mint.gg/free-3d-models/coach-tour-bus','license':'CC0','triangles':len(ob.data.polygons),'roadSupportedTires':len(valid),'roadSupportSpreadM':float(max(valid)-min(valid)),'proxyOverlapMeshes':len(collision),'dimensionsM':[L,W,H],'views':[]}
# Save candidate independently before rendering; comparison reuses exact reserve cameras.
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-mint-coach-1989-trial.blend'))
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']}
cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};worldset=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
PV=np.array([world(x,y,z)for x in [-L/2,L/2]for y in [-W/2,W/2]for z in [0,H+.2]])
oldrep={'limits':'Representative actual green bus inferred physical shape, size and local placement from three training photos, not exact same traffic moment. Modeled scenic non-operational geometry. Existing proxy overlaps only locally excluded.','ground':ground,'centerMap':ctr.tolist(),'lengthM':L,'widthM':W,'heightM':H,'newObjects':len(new),'proxyOverlaps':[(o.name,k)for o,old,ne,k in collision],'views':[]}
for i in [64,66]:
 cam.location=w(C[i]);co=(PV-C[i])@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;lo=np.maximum(np.floor(uv.min(0)-25).astype(int),0);hi=np.minimum(np.ceil(uv.max(0)+25).astype(int),[900,600]);x,y=lo;X,Y=hi
 s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 for on in [False,True]:
  for o in new:o.hide_render=not on
  for o,old,ne,k in collision:o.data=ne if on else old
  bpy.context.view_layer.update();s.render.filepath=str(O/f'mint-coach-reserve{i}-{"candidate"if on else"prior"}-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'variant':'candidate'if on else'prior','crop':[int(x),int(y),int(X),int(Y)],'seconds':time.time()-t})

(O/'mint-coach-render-public.json').write_text(json.dumps(rep,indent=2))
