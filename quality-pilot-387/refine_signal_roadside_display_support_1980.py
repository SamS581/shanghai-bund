"""Ground the source-measured roadside retaining face on existing mapped
terrain; improve inset with physical frames and actual unobstructed fascia.
Keep actual source support/sign geometry fixed. No baked people."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));S=json.load(open(O/'stairwell-actual-display-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];p=np.array(D['planeOrigin']);U=np.array(D['horizontalAxis']);N=np.array(D['frontNormal']);u0,u1=D['leftU'],D['rightU'];yb=D['groundCandidate'];yl,yr=D['leftTop'],D['rightTop'];ol,orr=D['openingLeftU'],D['openingRightU'];ot=D['openingTop'];ob=D['openingBottomCandidate'];th=D['thicknessInferredM'];s=bpy.context.scene;cam=s.camera
def w(v):return Vector((v[0],-v[2],v[1]))
def at(u,y,d=0):
 v=p+U*u+N*d;v[1]=y;return v
def mesh(name,V,F,mat,UV=None):
 me=bpy.data.meshes.new(name);me.from_pydata([w(v)for v in V],[],F);me.update();obj=bpy.data.objects.new(name,me);s.collection.objects.link(obj);me.materials.append(mat)
 if UV is not None:
  uv=me.uv_layers.new(name='Actual source fascia UV');ix=np.array([l.vertex_index for l in me.loops],np.int32);uv.data.foreach_set('uv',np.array(UV,np.float32)[ix].ravel())
 return obj
def box(name,a,b,lo,hi,front,back,mat):
 P=[at(u,y,d)for d in [front,back]for y in [lo,hi]for u in [a,b]]
 return mesh(name,P,[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(1,3,7,5),(0,4,6,2)],mat)
def face(name,a,b,lo,hi,depth,mat):
 P=[at(a,hi,depth),at(b,hi,depth),at(b,lo,depth),at(a,lo,depth)];return mesh(name,P,[(0,3,2,1)],mat,[(0,1),(1,1),(1,0),(0,0)])
mat=bpy.data.materials['1980 inferred matching gray retaining stone'].copy();mat.name='1980 inferred actual support below prior base'
# Existing terrain ray support was -6.33..-6.44 m. Weak photo ground
# correlation did not warrant moving mapped terrain. Extend only below
# visible source wall bottom; physical depth and lower edge inferred.
q=json.load(open(O/'stairwell-display-wall-render-public.json'));ground=[(v['u'],v['groundHits'][0][0])for v in q['groundRayAudit'] if v['groundHits']];assert len(ground)==8
us=np.linspace(u0,u1,18);V=[];F=[]
for u in us:
 z=np.interp(u,[x[0]for x in ground],[x[1]for x in ground])-.025
 V.extend([at(u,z),at(u,yb+.012),at(u,yb+.012,-th),at(u,z,-th)])
for i in range(len(us)-1):
 a=i*4
 for j in range(4):F.append((a+j,a+(j+1)%4,a+4+(j+1)%4,a+4+j))
F.extend([(0,3,2,1),tuple((len(us)-1)*4+i for i in range(4))]);mesh('1980 grounded continuous physical display wall foundation',V,F,mat)
# Real upper fascia on actual position: source65 clear band, no people.
fas=bpy.data.materials.new('1980 actual unobstructed blue upper fascia');fas.use_nodes=True;n=fas.node_tree.nodes;n.clear();L=fas.node_tree.links;t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(O/'stairwell-service-fascia-source65-private.png'));em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=.75;L.new(t.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface'])
face('1980 actual separate blue upper service fascia',ol+.026,orr-.026,ot-.32,ot,-.075,fas)
# Physically framed inset: dark shell and visible glass; avoid the failed
# photo-sampled middle section contaminated by actual foreground motion.
black=bpy.data.materials['1980 dark anodized cabinet frame'];blue=bpy.data.materials['1980 inferred blue glass recess'];bs=blue.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.013,.055,.105,1);bs.inputs['Emission Color'].default_value=(.012,.14,.38,1);bs.inputs['Emission Strength'].default_value=.22;bs.inputs['Metallic'].default_value=.15;bs.inputs['Roughness'].default_value=.24
# Lower luminous display/backlit service surface, thin vertical/horizontal
# frame profiles, slight recessed depth. Actual interior contents inferred.
panel=bpy.data.materials.new('1980 inferred inset ice-blue lighting panel');panel.use_nodes=True;pn=panel.node_tree.nodes.get('Principled BSDF');pn.inputs['Base Color'].default_value=(.025,.16,.27,1);pn.inputs['Emission Color'].default_value=(.015,.19,.44,1);pn.inputs['Emission Strength'].default_value=.65;pn.inputs['Roughness'].default_value=.32
face('1980 inferred illuminated cabinet lower panel',ol+.16,orr-.16,ob+.19,ob+.72,-.135,panel)
for u in [ol+.055,(ol+orr)/2,orr-.055]:
 box('1980 physically inferred narrow service mullion',u-.022,u+.022,ob+.095,ot-.30,-.06,-.12,black)
for y in [ob+.17,ob+.78,ot-.37]:
 box('1980 physically inferred horizontal service frame',ol+.04,orr-.04,y-.025,y+.025,-.058,-.111,black)
# Small neutral counter solid protruding under glass, source photo has
# actual bright cabinet and a horizontal sill; keep modeled fallback.
counter=bpy.data.materials.new('1980 inferred physical service sill');counter.use_nodes=True;bs=counter.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.21,.25,.26,1);bs.inputs['Roughness'].default_value=.6
box('1980 small recessed service sill',ol+.07,orr-.07,ob+.72,ob+.79,-.08,-.22,counter)
# No invented luminous sign technology. Real measured plaque/header exact.
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
rep={'limits':'Actual source panel and measured facade support fixed; lower foundation contacts existing mapped terrain rather than moving it from weak single-photo inference. Lower cabinet interior approximated; actual unobstructed source fascia and real signs.','foundationAdded':True,'terrainGroundRangeM':[min(z for _,z in ground),max(z for _,z in ground)],'views':[]}
for r in [64,66]:
 cam.location=w(C[r]);plan=json.load(open(O/'stairwell-display-wall-source-evaluation-public.json'));x,y,X,Y=next(v['crop']for v in plan['rows']if v['row']==r)
 s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600;bpy.context.view_layer.update();s.render.filepath=str(O/f'stairwell-display-wall-reserve{r}-grounded-private.png');t=time.time()
 if '--resume' not in __import__('sys').argv or not Path(s.render.filepath).exists():bpy.ops.render.render(write_still=True)
 rep['views'].append({'row':r,'crop':[x,y,X,Y],'seconds':time.time()-t,'alreadyRenderedIdenticalSetup': '--resume' in __import__('sys').argv})
# Physical eye-height source-adjacent viewpoints with ground ray from upper
# actual walkway, preserve same gaze and show the sign from two stations.
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=26;s.cycles.samples=20
deps=bpy.context.evaluated_depsgraph_get()
for i in [65,67]:
 P=C[i].copy();start=w(P);dr=Vector((0,0,-1));zz=None;obj=None
 for k in range(25):
  h,hit,normal,ix,o,matr=s.ray_cast(deps,start,dr,distance=10)
  if not h:break
  if normal.z>.7 and hit.z<C[i,1]-.25 and 'guard'not in o.name.lower():
   zz=float(hit.z);obj=o.name;break
  start=hit+dr*.01
 if zz is None:continue
 cam.location=w(P);cam.location.z=zz+1.65;target=w(np.array(S['logo']['center']));cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();s.render.filepath=str(O/f'stairwell-display-wall-eye{i}-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'walkingRow':i,'groundM':zz,'support':obj,'eyeHeightM':1.65,'seconds':time.time()-t})
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/'stairwell-display-wall-grounded-render-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-roadside-display-wall-grounded-1980-trial.blend'))
