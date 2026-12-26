"""Actual isolated physical render of paired licensed source scan LODs
from a consistent walking-eye perspective. Not a Bund scene or animated
visitor; compare geometry/texture detail before integration.
"""
import bpy,json,numpy as np,math,time
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/assets/hsrd-1438';D=json.load(open(p/'template-1443-public.json'));o=p/'actual-lod-1443';o.mkdir(exist_ok=True);rows=[];s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=20;s.cycles.adaptive_threshold=.04;s.cycles.use_denoising=False;s.render.use_persistent_data=False;s.render.resolution_x=640;s.render.resolution_y=768;s.render.resolution_percentage=100;s.view_settings.view_transform='Standard';s.view_settings.look='None'
world=bpy.data.worlds.new('1443 neutral actual daylight studio');world.use_nodes=True;world.node_tree.nodes.get('Background').inputs[0].default_value=(.62,.72,.82,1);world.node_tree.nodes.get('Background').inputs[1].default_value=.7;s.world=world
def area(name,pos,color,power,size):
 l=bpy.data.lights.new(name,'AREA');l.color=color;l.energy=power;l.shape='DISK';l.size=size;ob=bpy.data.objects.new(name,l);s.collection.objects.link(ob);ob.location=pos;ob.rotation_euler=(Vector((0,0,1.05))-ob.location).to_track_quat('-Z','Y').to_euler()
area('1443 key',(-3,-4,5),(1,.92,.83),450,4);area('1443 fill',(3,1,3),(.76,.85,1),200,4)
mesh=bpy.data.meshes.new('1443 physical ground');mesh.from_pydata([(-10,-10,0),(10,-10,0),(10,10,0),(-10,10,0)],[],[(0,1,2,3)]);mesh.update();floor=bpy.data.objects.new('1443 physical neutral ground',mesh);s.collection.objects.link(floor);ma=bpy.data.materials.new('1443 neutral ground');ma.diffuse_color=(.19,.19,.19,1);floor.data.materials.append(ma)
ca=bpy.data.cameras.new('1443 walking-eye camera');cam=bpy.data.objects.new('1443 walking-eye camera',ca);s.collection.objects.link(cam);s.camera=cam;cam.data.sensor_fit='VERTICAL';cam.data.sensor_height=24;cam.data.lens=25
P={(q['poseId'],q['lod']):q for q in D['templates'] if q.get('variant','original')=='original'}
for pair in D['pairedLODValidation']:
 id=pair['poseId']
 for heading in (['full','close'] if id in ('HSR0028-Body-055','HSR0161-Body-011') else ['full']):
  if heading=='full':cam.location=(1.2,-2.55,1.65);target=Vector((0,0,.93));cam.data.lens=25
  else:cam.location=(.52,-1.54,1.65);target=Vector((0,0,1.32));cam.data.lens=30
  cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
  for lod in ('lod2','lod1'):
   q=P[id,lod];co=bpy.data.collections[q['collection']];ob=bpy.data.objects.new('1443 isolated pose',None);ob.instance_type='COLLECTION';ob.instance_collection=co;s.collection.objects.link(ob)
   f=o/(id+'-'+heading+'-'+lod+'.png');s.render.filepath=str(f);t=time.time()
   if not f.exists():bpy.ops.render.render(write_still=True)
   assert f.stat().st_size>10000
   rows.append({'poseId':id,'lod':lod,'heading':heading,'actual':True,'cameraHeightM':1.65,'cameraDistanceM':float(np.linalg.norm(np.array(cam.location)[:2])),'meshFaces':q['faceCount'],'textureResolution':q['textureResolution'],'seconds':time.time()-t});bpy.data.objects.remove(ob,do_unlink=True);print('1443 isolated actual',id,heading,lod,flush=True)
(o/'report-1443-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual isolated studio physical render, same source scan pose with paired LOD, not a route scene or animated crowd.'},indent=2))

# Separate actual neutral clothing detail pairs, without asserting texture changes are accepted.
N=[q for q in D['templates'] if q.get('variant')=='neutral' and q['lod']=='lod2']
for q in N[:5]:
 id=q['poseId'];cam.location=(1.2,-2.55,1.65);cam.rotation_euler=(Vector((0,0,.93))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=25
 for kind,t in [('original',P[id,'lod2']),('neutral',q)]:
  ob=bpy.data.objects.new('1445 isolated clothing',None);ob.instance_type='COLLECTION';ob.instance_collection=bpy.data.collections[t['collection']];s.collection.objects.link(ob);f=o/(id+'-clothing-'+kind+'.png');s.render.filepath=str(f)
  if not f.exists():bpy.ops.render.render(write_still=True)
  bpy.data.objects.remove(ob,do_unlink=True);print('1445 isolated clothing actual',id,kind,flush=True)
# Actual orientation verification front/side candidates per common activity.
# The direction came from source shoe/ankle geometry, not any source person's
# identity. Contact sheets reveal any orientation errors before selection.
A={q['poseId']:q for q in json.load(open(p/'wardrobe-orientation-1444-public.json'))['rows']}
selected={}
for (id,lod),q in P.items():
 a=A[id]
 if lod=='lod2' and a['tentativeForwardQualified'] and q['activity'] not in selected:selected[q['activity']]=q
s.render.resolution_x=448;s.render.resolution_y=576;s.cycles.samples=12
for activity,q in sorted(selected.items()):
 id=q['poseId'];v=np.array(A[id]['feetDirectionLocalXY']);v=v/max(np.linalg.norm(v),1e-6);side=np.array([-v[1],v[0]])
 cam.location=(float(2.9*v[0]+.45*side[0]),float(2.9*v[1]+.45*side[1]),1.65);cam.rotation_euler=(Vector((0,0,.93))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=25
 co=bpy.data.collections[q['collection']];ob=bpy.data.objects.new('1446 isolated estimated front orientation',None);ob.instance_type='COLLECTION';ob.instance_collection=co;s.collection.objects.link(ob);f=o/(id+'-orientation-'+activity+'.png');s.render.filepath=str(f)
 if not f.exists():bpy.ops.render.render(write_still=True)
 bpy.data.objects.remove(ob,do_unlink=True);print('1446 actual estimated front orientation',id,activity,flush=True)
