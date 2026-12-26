"""Use authorized original daytime captures on the current physical
skyline with freshly computed model visibility; no skyline billboard.
New color fit four sources, four candidate-reserve color images.
Actual matched camera and translated eye-height render screening.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-native-day-1706';s=bpy.context.scene;cam=s.camera
d=json.load(open(O/'day-current-depth-private.json'));rows={q['name']:q for q in d['rows']};train=d['train'];reserves=d['reserve']
def mf(n,l,op,a,b=None):
 q=n.new('ShaderNodeMath');q.operation=op
 if hasattr(a,'bl_idname'):l.new(a,q.inputs[0])
 else:q.inputs[0].default_value=a
 if b is not None:
  if hasattr(b,'bl_idname'):l.new(b,q.inputs[1])
  else:q.inputs[1].default_value=b
 return q.outputs[0]
def vec(n,l,op,a,b=None):
 q=n.new('ShaderNodeVectorMath');q.operation=op
 if hasattr(a,'bl_idname'):l.new(a,q.inputs[0])
 else:q.inputs[0].default_value=a
 if b is not None:
  dest=q.inputs['Scale']if op=='SCALE'else q.inputs[1]
  if hasattr(b,'bl_idname'):l.new(b,dest)
  else:dest.default_value=b
 return q.outputs['Value'] if op in ('DOT_PRODUCT','DISTANCE','LENGTH') else q.outputs['Vector']
def group(name):
 g=bpy.data.node_groups.new(name,'ShaderNodeTree')
 for nm,ty in [('Color','NodeSocketColor'),('Weight','NodeSocketFloat')]:g.interface.new_socket(name=nm,in_out='OUTPUT',socket_type=ty)
 g.interface.new_socket(name='Viewer world location',in_out='INPUT',socket_type='NodeSocketVector')
 return g
children=[]
for nm in train:
 q=rows[nm];g=group('1706 actual day anchor '+nm);n=g.nodes;l=g.links;o=n.new('NodeGroupOutput');inp=n.new('NodeGroupInput');geo=n.new('ShaderNodeNewGeometry');C=np.array(q['centerBlender']);Q=vec(n,l,'SUBTRACT',geo.outputs['Position'],C)
 right=vec(n,l,'DOT_PRODUCT',Q,q['rightBlender']);down=vec(n,l,'DOT_PRODUCT',Q,q['downBlender']);depth=vec(n,l,'DOT_PRODUCT',Q,q['forwardBlender'])
 def m(op,a,b=None):return mf(n,l,op,a,b)
 u=m('ADD',m('MULTIPLY',m('DIVIDE',right,depth),q['fx']/q['W']),q['cx']/q['W'])
 v=m('SUBTRACT',1.,m('ADD',m('MULTIPLY',m('DIVIDE',down,depth),q['fy']/q['H']),q['cy']/q['H']))
 uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs['X']);l.new(v,uv.inputs['Y'])
 pic=n.new('ShaderNodeTexImage');pic.image=bpy.data.images.load(str(O/(nm+'-new-gated-private.png')),check_existing=True);pic.image.alpha_mode='STRAIGHT';pic.extension='CLIP';l.new(uv.outputs[0],pic.inputs[0])
 dp=n.new('ShaderNodeTexImage');dp.image=bpy.data.images.load(str(O/(nm+'-current-depth-private.png')),check_existing=True);dp.image.colorspace_settings.name='Non-Color';dp.extension='CLIP';dp.interpolation='Closest';l.new(uv.outputs[0],dp.inputs[0]);sep=n.new('ShaderNodeSeparateColor');l.new(dp.outputs['Color'],sep.inputs[0]);z=m('MULTIPLY',sep.outputs[0],4096.)
 err=m('ABSOLUTE',m('SUBTRACT',z,depth));tol=m('ADD',3.5,m('MULTIPLY',depth,.004));gate=m('MAXIMUM',0.,m('SUBTRACT',1.,m('DIVIDE',err,tol)))
 fromsrc=vec(n,l,'NORMALIZE',vec(n,l,'SUBTRACT',C,geo.outputs['Position']));fromview=vec(n,l,'NORMALIZE',vec(n,l,'SUBTRACT',inp.outputs['Viewer world location'],geo.outputs['Position']))
 incidence=m('ABSOLUTE',vec(n,l,'DOT_PRODUCT',fromsrc,geo.outputs['Normal']));inc=m('ADD',.2,m('MULTIPLY',.8,incidence));angle=m('MAXIMUM',.01,vec(n,l,'DOT_PRODUCT',fromsrc,fromview));pref=m('POWER',angle,3.0)
 # Prefer native closest direction but retain valid actual colors at other
 # views. Model-depth gating and source alpha protect unsupported surfaces.
 weight=m('MULTIPLY',m('MULTIPLY',m('MULTIPLY',pic.outputs['Alpha'],gate),m('GREATER_THAN',depth,30.)),m('MULTIPLY',inc,pref))
 l.new(pic.outputs['Color'],o.inputs['Color']);l.new(weight,o.inputs['Weight']);children.append((nm,g))
G=group('1706 actual multi-anchor day facade source');n=G.nodes;l=G.links;o=n.new('NodeGroupOutput');inp=n.new('NodeGroupInput')
sumw=None;sumc=None;maxw=None
for nm,child in children:
 t=n.new('ShaderNodeGroup');t.node_tree=child;l.new(inp.outputs['Viewer world location'],t.inputs[0]);w=t.outputs['Weight'];prior={'north-day-0':.85,'north-day-2':.85,'north-day-4':.85,'day-2-color':1.2,'day-north-color':1.2,'commons165':1.2}[nm];ww=mf(n,l,'MULTIPLY',w,prior);c=vec(n,l,'SCALE',t.outputs['Color'],ww);sumw=ww if sumw is None else mf(n,l,'ADD',sumw,ww);sumc=c if sumc is None else vec(n,l,'ADD',sumc,c);maxw=w if maxw is None else mf(n,l,'MAXIMUM',maxw,w)
color=vec(n,l,'SCALE',sumc,mf(n,l,'DIVIDE',1.,mf(n,l,'MAXIMUM',sumw,1e-6)));weight=mf(n,l,'MINIMUM',.98,mf(n,l,'MULTIPLY',maxw,2.4))
l.new(color,o.inputs['Color']);l.new(weight,o.inputs['Weight'])
# Modify only current physically rendered east skyline material slots.
# Preserve alternate day baseline (physically shaded dusk-derived material fallback).
# Match broad overcast condition in both lighting variants, not the earlier unrelated sunny morning.
N=s.world.node_tree.nodes;L=s.world.node_tree.links;bg=next(q for q in N if q.type=='BACKGROUND')
for li in list(bg.inputs['Color'].links):L.remove(li)
# Reference patch [213,215,215] sRGB from independent CC BY-SA source sky.
# No use of held-out photo colors. Actual same geometry, representative overcast condition.
bg.inputs['Color'].default_value=(.6654,.6795,.6795,1.);bg.inputs['Strength'].default_value=1.
for ob in s.objects:
 if ob.type=='LIGHT' and ob.data.type=='SUN':ob.data.energy=0.
base_mats={};new_mats={};changed=[]
for m in list(bpy.data.materials):
 if not m.use_nodes or not m.name.startswith('1672 projected '):continue
 new=m.copy();new.name='1706 actual day '+m.name;nn=new.node_tree.nodes;ll=new.node_tree.links;out=next((q for q in nn if q.bl_idname=='ShaderNodeOutputMaterial' and q.is_active_output),None)
 if not out or not out.inputs['Surface'].is_linked:continue
 old=out.inputs['Surface'].links[0].from_socket;ll.remove(out.inputs['Surface'].links[0]);gr=nn.new('ShaderNodeGroup');gr.node_tree=G
 for j,key in enumerate(('LOC_X','LOC_Y','LOC_Z')):
  driver=gr.inputs['Viewer world location'].driver_add('default_value',j).driver;driver.type='AVERAGE';v=driver.variables.new();v.type='TRANSFORMS';v.name='cam_pos';v.targets[0].id=cam;v.targets[0].transform_type=key;v.targets[0].transform_space='WORLD_SPACE'
 em=nn.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.0;ll.new(gr.outputs['Color'],em.inputs['Color']);mix=nn.new('ShaderNodeMixShader');ll.new(gr.outputs['Weight'],mix.inputs[0]);ll.new(old,mix.inputs[1]);ll.new(em.outputs[0],mix.inputs[2]);ll.new(mix.outputs[0],out.inputs['Surface']);new.cycles.emission_sampling='NONE';m.use_fake_user=True;new.use_fake_user=True;new_mats[m.name]=new;changed.append(m.name)
slots=[]
for ob in s.objects:
 if ob.type!='MESH':continue
 for j,slot in enumerate(ob.material_slots):
  m=slot.material
  if m and m.name in new_mats:slots.append((ob,j,m,new_mats[m.name]))
def apply(enabled):
 for ob,j,m,new in slots:ob.material_slots[j].material=new if enabled else m
report={'trainColorSources':train,'candidateReserveColorSources':reserves,'modifiedMaterialNames':changed,'materialSlots':len(slots),'limits':'Current exact modeled depth, new conservative alpha gates and source-view angle weights. Original daytime imagery captured different exposures/lighting states. Day appearance on existing explicit 3D surfaces, not an exact reconstruction of lighting or geometry; source camera fits not globally unseen. Independent new-color reserve test is local image benchmark.'}
(O/'native-day-render-public.json').write_text(json.dumps(report,indent=2))
# Save actual candidate physical scene with all geometry before memory
# reduction and preview. Source data remains packed private.
apply(True);bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-native-day-1706.blend'))
# Memory-bounded render of actual east scenic view. No change to geometry
# in saved candidate. Fixed camera screen and same settings per A/B.
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=True
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):
  ob.hide_render=True
cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False
def source_view(q):
 W,H=q['W'],q['H'];scale=768/max(W,H);s.render.resolution_x=round(W*scale);s.render.resolution_y=round(H*scale);cam.location=Vector(q['centerBlender']);R=Vector(q['rightBlender']);U=-Vector(q['downBlender']);F=-Vector(q['forwardBlender']);cam.rotation_euler=Matrix((R,U,F)).transposed().to_euler();cam.data.lens=36*q['fx']/W;cam.data.shift_x=(W/2-q['cx'])/W;cam.data.shift_y=(q['cy']-H/2)/W
def walking(c):
 cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);direction=np.array(cfg['targetXYZ'])-c0
 def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
 cam.location=w(c);cam.rotation_euler=(w(c+direction)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0.;s.render.resolution_x=540;s.render.resolution_y=360
report['actualPreviewViews']=[]
def render(label,enabled):
 apply(enabled);s.render.filepath=str(O/(label+'.png'));st=time.time();bpy.ops.render.render(write_still=True);report['actualPreviewViews'].append({'name':label,'seconds':time.time()-st,'candidate':enabled,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'native-day-render-public.json').write_text(json.dumps(report,indent=2))
for nm in ['day-north-color','north-day-1','north-day-3','north-day-5']:
 source_view(rows[nm]);render(nm+'-baseline-preview',False);render(nm+'-native-preview',True)
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);walking(c0);render('walk-baseline-preview',False);render('walk-native-preview',True);walking(c0+[-.45,0,-4.]);render('walk-translated-native-preview',True)
