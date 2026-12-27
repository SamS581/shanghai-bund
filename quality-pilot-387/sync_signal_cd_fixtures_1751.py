"""Synchronize exact selected night C/D geometry to day and dusk while keeping mode-specific optical appearance; actual paired views."""
import bpy,numpy as np,json,time,sys,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-rim-emission-selected-trial-1749';P=J/'signal-longitudinal-lamp-render-1743';O=J/'signal-cd-shared-modes-1751';O.mkdir(exist_ok=True)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ('day','dusk');s=bpy.context.scene;c=s.camera
exact=[f'1743 {n} grounded {part}' for n in ('C','D') for part in ('pier','pole-shade')]
assert all(bpy.data.objects.get(n) is None for n in exact)
source=A/'signal-night-rim-emission-1749.blend'
with bpy.data.libraries.load(str(source),link=False) as (df,dt):
 assert all(n in df.objects for n in exact);dt.objects=list(exact)
objs=dt.objects;rep={'mode':mode,'limits':'Exact night-selected C/D meshes, no added lights in day/dusk. Adjust opal emission only. Same local standing and walking camera views. No change to navigation.','meshes':[],'actualViews':[]}
def digest(obj):
 v=np.array([tuple(obj.matrix_world@x.co)for x in obj.data.vertices]);loops=np.array([x.vertex_index for x in obj.data.loops],dtype='<i4')
 return hashlib.sha256(np.rint(v*1e5).astype('<i8').tobytes()+loops.tobytes()).hexdigest()
for ob in objs:
 s.collection.objects.link(ob);ob.hide_render=True
 rep['meshes'].append({'name':ob.name,'worldHash':digest(ob),'triangles':len(ob.data.polygons)})
# Imported materials only; night has visual opal, daylight unlit. No emitters or new lights imported.
materials={m for ob in objs for m in ob.data.materials}
for m in materials:
 if 'opal' in m.name.lower():
  p=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');p.inputs['Emission Strength'].default_value=.25 if mode=='dusk' else 0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;c.data.shift_x=c.data.shift_y=0;c.data.lens=24;s.render.resolution_x=900;s.render.resolution_y=600
r=json.load(open(P/'night-additional-lantern-render-public.json'))
rp=O/(mode+'-shared-cd-public.json')
if rp.exists():
 old=json.load(open(rp));assert old['meshes']==rep['meshes'] and old['mode']==mode
 for q in old['actualViews']:
  fp=O/(mode+'-'+q['label']+'.png');b=bpy.data.images.load(str(fp),check_existing=False);assert tuple(b.size)==(900,600);bpy.data.images.remove(b);rep['actualViews'].append(q)
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def render(q,active):
 for ob in objs:ob.hide_render=not active
 lab=q['label'].replace('candidate','selected'if active else'prior');
 if any(x['label']==lab for x in rep['actualViews']):return
 c.location=w(q['C']);c.rotation_euler=(w(q['T'])-c.location).to_track_quat('-Z','Y').to_euler();lab=q['label'].replace('candidate','selected'if active else'prior');s.render.filepath=str(O/(mode+'-'+lab+'.png'));start=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-start});(O/(mode+'-shared-cd-public.json')).write_text(json.dumps(rep,indent=2))
for q in r['actualViews']:
 if q['label'].endswith('candidate'):
  render(q,False);render(q,True)
for ob in objs:ob.hide_render=False
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-shared-{mode}-cd-1751.blend'))
