"""Transfer only selected physical tower geometry into independent day/night lighting scenes."""
import bpy,json,numpy as np,time,os,hashlib
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-corrected-shaft-modes-1796';O.mkdir(exist_ok=True);mode=os.environ['BUND_LIGHT_MODE'];assert mode in ('day','night');source=Path(os.environ['BUND_SELECTED_PHYSICAL_SCENE'])
s=bpy.context.scene;c=s.camera;D=J/'signal-south-guangming-1768';cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};crop=[390,100,710,755]
names=['1651 Bright source-consistent physical crown','1772 Guangming physical visible podium relief','1788 measured bevelled physical shaft','1791 connected crown and podium cap','1794 measured six-sided crown and architectural spire']
syncWall=os.environ.get('BUND_SYNC_WALL','0')=='1'
rep={'limits':'Physically selected measured tower geometry only; no dusk photographic appearance layers transferred. Existing day/night worlds and fixtures unchanged; approximate material appearance, no claim of independent true lighting capture.','mode':mode,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(mode+'-'+lab+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/(mode+'-sync-public.json')).write_text(json.dumps(rep,indent=2))
if not (O/(mode+'-69-baseline.png')).exists():look(69);render('69-baseline')
else:rep['actualViews'].append({'label':'69-baseline','reusedExactCP886':True})
old=bpy.data.objects[names[0]];assert old.type=='MESH';rep['removedOriginalFaces']=len(old.data.polygons);bpy.data.objects.remove(old,do_unlink=True)
# Existing physical objects must be absent in target; replace only the exact named source building.
assert not any(n in bpy.data.objects for n in names)
with bpy.data.libraries.load(str(source),link=False)as(src,dst):
 assert all(n in src.objects for n in names),[(n,n in src.objects)for n in names];dst.objects=names
replacement=bpy.data.materials.new('1796 neutral mode-safe exterior stone');replacement.use_nodes=True;b=next(q for q in replacement.node_tree.nodes if q.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(.43,.40,.35,1);b.inputs['Roughness'].default_value=.76
rep['sanitizedModeMaterials']=[]
def geo_hash(o):
 v=np.asarray([tuple(o.matrix_world@q.co)for q in o.data.vertices],dtype='<f4');f=np.asarray([i for p in o.data.polygons for i in p.vertices],dtype='<i4');return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
for o in dst.objects:
 assert o and o.type=='MESH';s.collection.objects.link(o);used=set(p.material_index for p in o.data.polygons)
 for j in used:
  m=o.data.materials[j]
  if not m or not m.use_nodes:continue
  nodes=m.node_tree.nodes
  if any(n.type in ('TEX_IMAGE','EMISSION')for n in nodes):
   rep['sanitizedModeMaterials'].append(m.name);o.data.materials[j]=replacement;continue
  # Remove sky/dusk emissive windows from day mode, restrained night mode.
  if mode=='day':
   for n in nodes:
    if n.type=='BSDF_PRINCIPLED' and 'Emission Strength' in n.inputs:n.inputs['Emission Strength'].default_value=0
rep['worldMeshSHA256']={o.name:geo_hash(o)for o in dst.objects}
if syncWall:
 guardName='1651 retaining edges and inferred non-notch guard';guard=bpy.data.objects[guardName];base=J/'signal-guangming-measured-crown-1794/signal-dusk-measured-crown-1794.blend'
 with bpy.data.libraries.load(str(base),link=False)as(src2,dst2):dst2.objects=[guardName]
 original=dst2.objects[0];same=geo_hash(original)==geo_hash(guard);bpy.data.objects.remove(original,do_unlink=True)
 if not same:
  rep['wallSyncSkipped']='Existing mode guard differs from original validated dusk guard; preserve rather than blindly modify.'
  syncWall=False
 else:
  mats0=list(guard.data.materials)
  with bpy.data.libraries.load(str(source),link=False)as(src3,dst3):
   wallNames=[x for x in src3.objects if x.startswith('1792 continuous stone parapet') or x.startswith('1792 connected graded photographic-pattern stone deck') or x.startswith('1792 photographed plinth lamp') or x.startswith('1803 intermediate')]
   assert len(wallNames)>=8 and guardName in src3.objects;dst3.objects=[guardName]+wallNames
  newguard=dst3.objects[0];assert len(newguard.data.materials)==len(mats0);oldMesh=guard.data;guard.data=newguard.data
  for i,m in enumerate(mats0):guard.data.materials[i]=m
  bpy.data.objects.remove(newguard,do_unlink=True)
  for obj in dst3.objects[1:]:
   s.collection.objects.link(obj)
   if mode=='day':
    for m in obj.data.materials:
     if m and m.use_nodes:
      for n in m.node_tree.nodes:
       if n.type=='BSDF_PRINCIPLED' and 'Emission Strength' in n.inputs:n.inputs['Emission Strength'].default_value=0
  rep['wallWorldMeshSHA256']={obj.name:geo_hash(obj)for obj in dst3.objects[1:]};rep['guardUpdatedFromVerifiedSameBaseline']=True
look(69);render('69-candidate');look(73,False);s.render.resolution_x=900;s.render.resolution_y=818
if syncWall:
 deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=[242.58,581.85];inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.)
 if ok:
  y=float((deck.matrix_world@p).z);pos=np.array([xz[0],y+1.65,xz[1]]);tar=pos+np.array([-25.,1.,8.]);c.location=w(pos);c.rotation_euler=(w(tar)-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*620/1050;s.render.resolution_x=900;s.render.resolution_y=566;rep['actualEyeHeightM']=1.65
render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-corrected-shaft-1796.blend'))
