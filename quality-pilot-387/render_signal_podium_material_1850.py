"""Apply fixed corroborated native stone/glass reflectance estimates to existing physical podium.
Same structural geometry and reserve cameras; compare against selected geometry-only material."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-guangming-podium-material-1848';O=J/'signal-guangming-podium-material-render-1850';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-guangming-podium-fit-1844/podium-support-fit-public.json'));W=np.array(fit['candidateSupportXZ']);cams={q['row']:q for q in json.load(open(J/'signal-guangming-podium-support-1841/podium-support-cameras-public.json'))['views']};s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];ob=bpy.data.objects['1845 connected measured-inset Guangming podium'];me=ob.data;bpy.context.view_layer.update()
V=np.array([tuple(ob.matrix_world@v.co)for v in me.vertices],dtype=np.float64)[:,[0,2,1]]*[1,1,-1]
UV=me.uv_layers.new(name='1848 fixed podium face coordinates');arr=np.zeros((len(me.loops),2),np.float32);base=list(me.materials);counts={};maps={}
for i in [1,2,3]:
 for kind,mi in [('stone',0),('glass',3)]:
  m=base[mi].copy();m.name=f'1850 edge{i} supported {kind} reflectance';m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF');tex=N.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(A/f'edge-{i}-{kind}-private.png'));tex.image.pack();tex.extension='CLIP';uv=N.new('ShaderNodeUVMap');uv.uv_map=UV.name;L.new(uv.outputs[0],tex.inputs['Vector'])
  mix=N.new('ShaderNodeMixRGB');mix.blend_type='MIX';sock=b.inputs['Base Color'];prev=sock.links[0].from_socket if sock.is_linked else None
  if prev:L.new(prev,mix.inputs[1])
  else:mix.inputs[1].default_value=sock.default_value
  alpha=N.new('ShaderNodeMath');alpha.operation='MULTIPLY';alpha.inputs[1].default_value=.78 if kind=='stone'else .72;L.new(tex.outputs['Alpha'],alpha.inputs[0]);L.new(alpha.outputs[0],mix.inputs[0]);L.new(tex.outputs['Color'],mix.inputs[2]);L.new(mix.outputs[0],sock)
  me.materials.append(m);maps[(i,mi)]=len(me.materials)-1;counts[(i,mi)]=0
# Assign exact physical facade faces. Main union front faces 2,3,4 reversed W3->W4 etc.
for p in me.polygons:
 mi=p.material_index
 if mi not in [0,3]:continue
 v=V[list(p.vertices)];cent=v.mean(0);xz=cent[[0,2]];best=None
 if p.index in [2,3,4] and mi==0:best={2:3,3:2,4:1}[p.index]
 elif p.index>=8:
  # Only exterior near-vertical facade/glass faces, not caps or stone profile sides.
  if abs(p.normal.z)>.35:continue
  for i in [1,2,3]:
   a,b=W[i],W[(i+1)%6];e=b-a;L0=np.linalg.norm(e);e/=L0;n=np.array([e[1],-e[0]]);d=(xz-a)@n;l=(xz-a)@e
   nw=np.array([p.normal.x,-p.normal.y])
   if -.025<d<.30 and -.15<l<L0+.15 and nw@n>.85:
    if best is None:best=i
 if best is None:continue
 i=best;a,b=W[i],W[(i+1)%6];e=b-a;L0=np.linalg.norm(e);e/=L0
 for loop in p.loop_indices:
  q=V[me.loops[loop].vertex_index];arr[loop]=[(q[[0,2]]-a)@e/L0,(q[1]+5.56)/(23.31+5.56)]
 p.material_index=maps[(i,mi)];counts[(i,mi)]+=1
UV.data.foreach_set('uv',arr.ravel())
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=28;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def w(v):return Vector((v[0],-v[2],v[1]))
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();width,height=q['W'],q['H'];c.data.lens=36*q['F']/width;s.render.resolution_x=width;s.render.resolution_y=height;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=[320,245,790,710];s.render.border_min_x=x0/width;s.render.border_max_x=x1/width;s.render.border_min_y=(height-y1)/height;s.render.border_max_y=(height-y0)/height
def eye(xz,heading,up=.65):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok,xz
 p=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);q=p+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(p);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
report={'limits':'Fixed physical albedo estimates from native training captures, no direct source emission; same geometry. Limited support and uncertainty, independent local reserve colors never used in bake.','assignedFaces':{f'{i}-{mi}':c for (i,mi),c in counts.items()},'actualViews':[]}
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));t=time.time();bpy.ops.render.render(write_still=True);report['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'material-render-public.json').write_text(json.dumps(report,indent=2))
for i in [62,69,70]:look(i);render(f'{i}-candidate')
eye([242.58,581.85],[-1,.32]);s.cycles.samples=48;s.cycles.adaptive_threshold=.09;render('eye-west')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-podium-native-material-1850.blend'))
