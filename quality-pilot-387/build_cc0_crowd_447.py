"""Physically placed diverse anonymous CC0 synthetic pedestrians.
Reuse existing observed density-band positions from frozen training capture;
no visitor likeness, texture or tracking. Higher-resolution real 3D models,
not camera-facing cards. Static poses here; animation remains future work."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';d=p/'people-445-mint';meta=json.load(open(d/'manifest.json'));rng=np.random.default_rng(447);templates=[]
# Import and center actual existing CC0 mesh at feet, scale to plausible
# human stature. Keep template collections off-scene; instance shared mesh.
for info in meta['models']:
 before=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=str(d/info['file']));objs=[o for o in bpy.data.objects if o not in before];mesh=[o for o in objs if o.type=='MESH'];assert mesh,info['slug']
 P=[]
 for o in mesh:P.extend([tuple(o.matrix_world@v.co) for v in o.data.vertices])
 q=np.asarray(P);lo=q.min(0);hi=q.max(0);h=float(hi[2]-lo[2]);assert h>0
 stature={'walking-pedestrian-man':1.77,'walking-pedestrian-woman':1.64,'man-in-winter-coat':1.80,'woman-in-winter-coat':1.66,'chinese-woman-in-casual-clothes':1.65,'tourist-with-camera':1.76}[info['slug']];scale=stature/h;center=Vector(((lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]));C=bpy.data.collections.new('CC0 crowd template '+info['slug'])
 for o in mesh:
  me=o.data.copy();me.transform(Matrix.Scale(scale,4)@Matrix.Translation(-center)@o.matrix_world);n=bpy.data.objects.new('CC0 synthetic '+info['slug'],me);C.objects.link(n)
  # glTF materials preserve actual public CC0 model textures and normals.
 for o in objs:bpy.data.objects.remove(o,do_unlink=True)
 templates.append({'slug':info['slug'],'collection':C,'stature':stature,'sourceTriangles':info['triangles'],'sourceHeight':h,'walking':info['slug'].startswith('walking-'),'tourist':info['slug']=='tourist-with-camera'})
old=[o for o in bpy.data.objects if o.name.startswith('synthetic visitor density') and o.instance_collection];assert len(old)>100
rows=[];removed=0;counts={q['slug']:0 for q in templates}
for o in old:
 x,z=float(o.location.x),float(-o.location.y);y=float(o.location.z)
 # No standing inside observed vendor/cart footprint or umbrella pole.
 if ((x-30.51)**2+(z-121.85)**2<1.4**2) or ((x-31.35)**2+(z-125.25)**2<1.1**2):removed+=1;continue
 # Fixed anonymous population, no viewpoint-dependent toggling.
 choice=templates[int(rng.choice(len(templates),p=[.23,.23,.16,.14,.16,.08]))];n=bpy.data.objects.new('crowd CC0 '+choice['slug'],None);bpy.context.collection.objects.link(n);n.instance_type='COLLECTION';n.instance_collection=choice['collection'];n.location=(x,-z,y);s=float(rng.uniform(.95,1.045));n.scale=(s,s,s)
 # Direction along promenade for walkers; standing people may face river.
 if choice['walking']:yaw=float(rng.choice([0.,math.pi])+rng.normal(0,.22))
 elif choice['tourist']:yaw=float(math.pi/2+rng.normal(0,.35))
 else:yaw=float(rng.choice([0.,math.pi,math.pi/2,-math.pi/2],p=[.24,.20,.42,.14])+rng.normal(0,.35))
 n.rotation_euler[2]=yaw;n.hide_render=False;counts[choice['slug']]+=1;rows.append({'type':choice['slug'],'positionXZ':[x,z],'scale':s,'yaw':yaw})
for o in old:o.hide_render=True
report={'sourceModels':[{'slug':q['slug'],'statureM':q['stature'],'sourceTriangles':q['sourceTriangles'],'sourceHeightM':q['sourceHeight']} for q in templates],'instances':len(rows),'densitySource':'Earlier frozen training camera anonymous pedestrian density bands; position samples are synthesized, not real visitor paths','excludedCartOverlap':removed,'modelCounts':counts,'limits':'Six actual freely released CC0 synthetic model meshes. Positions are anonymous population estimates. Static representative poses, no identity, animation or authentic individual reconstruction. No camera-facing cards.'}
(p/'people-445-mint/crowd-447-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-447-crowd-candidate.blend'))
