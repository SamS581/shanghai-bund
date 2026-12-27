"""Actual C/D grounded fixture candidate for night/day/dusk. Source fitted
geometry and inferred visual illumination. No operational or navigation claims."""
import bpy,numpy as np,json,time,math,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-longitudinal-lamp-candidate';O=J/'signal-longitudinal-lamp-render-1743';O.mkdir(exist_ok=True)
mode=sys.argv[sys.argv.index('--')+1] if '--'in sys.argv else 'night';assert mode in ('night','day','dusk')
s=bpy.context.scene;cam=s.camera;ag=json.load(open(A/'additional-lantern-physical-public.json'))
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
dg=bpy.context.evaluated_depsgraph_get();rep={'mode':mode,'limits':'Two independently source-constrained lamp/shade and visually estimated partially observed stone piers. Actual grounding and duplicate/overlap audit; initial light 230 Blender W visual trial per lamp, not real fixture power. Same original A/B and all other scene lights. No navigation edit.','fixtures':[],'actualViews':[]}
mats=[]
for m in ag['materials']:
 z=bpy.data.materials.new('1743 '+m['name']);z.use_nodes=True;nd=z.node_tree.nodes;lk=z.node_tree.links;p=next(n for n in nd if n.type=='BSDF_PRINCIPLED');p.inputs['Base Color'].default_value=(*m['baseColor'],1);p.inputs['Roughness'].default_value=m['roughness'];p.inputs['Metallic'].default_value=m['metallic']
 if m['id']==3:
  p.inputs['Transmission Weight'].default_value=m['transmissionWeightCandidate'];p.inputs['Emission Color'].default_value=(*m['emissionColorCandidate'],1);p.inputs['Emission Strength'].default_value=2.25 if mode=='night' else .25 if mode=='dusk'else 0.;z.cycles.emission_sampling='NONE'
 if m['id']>=6:
  geom=nd.new('ShaderNodeNewGeometry');tex=nd.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=95;tex.inputs['Detail'].default_value=2.5;lk.new(geom.outputs['Position'],tex.inputs['Vector']);r=nd.new('ShaderNodeValToRGB');rgb=np.array(m['baseColor']);r.color_ramp.elements[0].color=(*(rgb*.72),1);r.color_ramp.elements[1].color=(*(rgb*1.16),1);lk.new(tex.outputs['Fac'],r.inputs[0]);lk.new(r.outputs['Color'],p.inputs['Base Color']);b=nd.new('ShaderNodeBump');b.inputs['Strength'].default_value=.5;b.inputs['Distance'].default_value=.001;lk.new(tex.outputs['Fac'],b.inputs['Height']);lk.new(b.outputs['Normal'],p.inputs['Normal'])
 mats.append(z)
objects=[];lights=[];positions=[]
for name,q in ag['candidates'].items():
 x,z=q['axisXZ'];P=np.array(q['footprintCapXZ']);lo=P.min(0);hi=P.max(0);support=[]
 # 3x3 strictly inside coping footprint, actual floor rays must support stone.
 for u in [.15,.5,.85]:
  for v in [.15,.5,.85]:
   q0=P[0]+u*(P[1]-P[0])+v*(P[3]-P[0]);h,p,n,idx,obj,T=s.ray_cast(dg,w([q0[0],3,q0[1]]),Vector((0,0,-1)),distance=10)
   support.append({'object':obj.name if h else None,'y':float(p.z)if h else None})
 assert all(r['object']=='1656 upper path scoped to fitted landward edge' for r in support),(name,support)
 assert all(r['y']-q['pierBodyBottomY']>=-.002 and r['y']-q['pierBodyBottomY']<.10 for r in support)
 # Existing literal lamps or piers in local bounding region must not duplicate.
 nearby=[]
 for ob in s.objects:
  if ob.type!='MESH' or ob.hide_render:continue
  if not any(k in ob.name.lower()for k in ('lamp','lantern','pier','rail','guard')):continue
  v=np.array([tuple(ob.matrix_world@Vector(b))for b in ob.bound_box]);xz=v[:,[0,1]]*[1,-1]
  if not np.all((xz.max(0)>=lo-.1)&(xz.min(0)<=hi+.1)):continue
  if 'lamp'in ob.name.lower() or 'lantern'in ob.name.lower():
   nearby.append(ob.name)
 assert not nearby,(name,nearby)
 for part in ['pier','pole-shade']:
  d=np.load(A/f'additional-lantern-{name}-{part}-unselected.npz');me=bpy.data.meshes.new(f'1743 {name} grounded {part}');me.from_pydata([tuple(w(v))for v in d['V']],[],d['F'].tolist());me.update()
  for m in mats:me.materials.append(m)
  me.polygons.foreach_set('material_index',d['M'].astype(np.int32));uv=me.uv_layers.new(name='1743 local fixture metric UV');uv.data.foreach_set('uv',d['UV'].astype(np.float32).ravel())
  ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);objects.append(ob)
 # Explicitly approximate one warm directional light matching earlier selected setting.
 pos=[x,(q['capTopY']+q['lowerRimY'])/2,z];ld=bpy.data.lights.new(f'1743 inferred {name} warm visual luminaire','SPOT');ld.energy=230. if mode=='night'else 0.;ld.color=(1,.89,.72);ld.spot_size=math.radians(115);ld.spot_blend=.32;ld.shadow_soft_size=.12
 light=bpy.data.objects.new(ld.name,ld);s.collection.objects.link(light);light.location=w(pos);light.rotation_euler=w([-.268858,-.947416,.173548]).to_track_quat('-Z','Y').to_euler();light.hide_render=mode!='night';lights.append(light)
 rep['fixtures'].append({'name':name,'supportRays':support,'newLightPositionXYZ':pos,'visualEnergy':ld.energy})
 positions.append(np.array([x,z]))
# Note rail endpoints may physically overlap coping as in source; no blanket rail deletion.
def toggle(active):
 for z in objects:z.hide_render=not active
 for z in lights:z.hide_render=not active or mode!='night'
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=40 if mode=='night' else 24;s.cycles.adaptive_threshold=.08;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
# Actual walk eye positions from floor support rays inland of each fixture.
tangent=(positions[1]-positions[0]);tangent/=np.linalg.norm(tangent);inland=np.array([-tangent[1],tangent[0]])
view=[];toggle(False);bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
for i,pos in enumerate(positions):
 for offset in [2.4,2.,3.,1.7]:
  p0=pos+offset*inland-tangent*2.2;h,p,n,idx,ob,T=s.ray_cast(dg,w([p0[0],3,p0[1]]),Vector((0,0,-1)),distance=10)
  if h and ob.name=='1656 upper path scoped to fitted landward edge':
   C=[p0[0],float(p.z)+1.65,p0[1]];T0=[pos[0]+tangent[0]*2.,float(p.z)+1.65,pos[1]+tangent[1]*2.];view.append((C,T0));break
assert len(view)==2
def render(label,C,T,active):
 toggle(active);cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;s.render.resolution_x=900;s.render.resolution_y=600;s.render.filepath=str(O/(mode+'-'+label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'C':C,'T':T});(O/(mode+'-additional-lantern-render-public.json')).write_text(json.dumps(rep,indent=2))
for i,(C,T)in enumerate(view):render(f'walk-{i+1}-baseline',C,T,False);render(f'walk-{i+1}-candidate',C,T,True)
toggle(True);bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-additional-lantern-candidate-1743.blend'))
