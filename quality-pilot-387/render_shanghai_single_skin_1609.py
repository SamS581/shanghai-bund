"""Actual source-informed 118F single-skin Shanghai Tower observation
deck candidate, physical glazing and skyline incl mapped distant bridges.
Scoped host proxy clipping, no exterior survey/actual route certification."""
import bpy,bmesh,json,math,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_elevated_city_gallery_1512.py').read_text();exec(compile(src.split('# Reuse exact prior camera')[0],'elevated_baseline','exec'));J=p/'journey-expansion-1493';D=J/'shanghai-118f-single-skin-candidate';O=D/'actual-1609';O.mkdir(exist_ok=True);q=json.load(open(D/'shanghai-118f-single-skin-public.json'));A=np.load(D/'shanghai-118f-single-skin-mesh.npz');C=np.array(q['centerEstimateXZ']);floor=q['floorY'];top=q['ceilingY']
hidden=[];clip={}
# Pearl gallery old prototype far away, hide it in new observation-deck
# candidate only. Host-specific legacy interior/box proxies explicitly.
for obj in bpy.context.scene.objects:
 n=obj.name
 if n=='1499 gallery' or n.startswith(('1555 Shanghai','1555 observation','1555 118F','1555 north')):
  obj.hide_render=True;hidden.append(n)
for name in ['measured upperLandmarks','Shanghai Tower physical lower shell']:
 obj=bpy.data.objects.get(name)
 if not obj or obj.type!='MESH':continue
 old=obj.data;bm=bmesh.new();bm.from_mesh(old);bm.verts.ensure_lookup_table();W=np.array([tuple(obj.matrix_world@v.co)for v in bm.verts]);X=np.stack([W[:,0],W[:,2],-W[:,1]],1);r=np.linalg.norm(X[:,[0,2]]-C,axis=1);remove=[]
 for f in bm.faces:
  v=[i.index for i in f.verts]
  # upper host surfaces in the room height band or above it are not
  # retained old host geometry. Preserve below lower cutoff and unrelated towers.
  if max(r[v])<80 and max(X[v,1])>=floor-.25:remove.append(f)
 if remove:
  me=old.copy();bm2=bmesh.new();bm2.from_mesh(me);bm2.faces.ensure_lookup_table();bm.faces.ensure_lookup_table();indices=[f.index for f in remove];bmesh.ops.delete(bm2,geom=[bm2.faces[i]for i in indices],context='FACES');bm2.to_mesh(me);bm2.free();me.update();obj.data=me
 clip[name]=len(remove);bm.free()
# Physical interior PBR, glass transmission, no opaque blues.
colors=[(.095,.095,.10),(.12,.12,.12),(.52,.54,.55),(.055,.058,.06),(.96,.98,.985),(.52,.55,.55),(.22,.22,.23),(.16,.17,.18),(.11,.11,.12),(.065,.07,.075)]
rough=[.24,.74,.28,.24,.018,.56,.69,.48,.63,.38];metal=[.0,.0,.85,.55,.0,.0,.0,.3,.0,.5]
mats=[]
for i,c in enumerate(colors):
 m=basic('1609 118F '+str(i),c,rough[i],metal[i]);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF')
 if i==4:b.inputs['Transmission Weight'].default_value=1.;b.inputs['IOR'].default_value=1.49
 if i==0:
  geo=n.new('ShaderNodeNewGeometry');tx=n.new('ShaderNodeTexNoise');tx.inputs['Scale'].default_value=60.;tx.inputs['Detail'].default_value=3.;l.new(geo.outputs['Position'],tx.inputs['Vector']);mix=n.new('ShaderNodeMixRGB');l.new(tx.outputs['Fac'],mix.inputs[0]);mix.inputs[1].default_value=(.075,.075,.082,1);mix.inputs[2].default_value=(.115,.115,.12,1);l.new(mix.outputs[0],b.inputs['Base Color'])
 if i==8:
  g=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],sep.inputs[0]);x=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',sep.outputs['X'],.027));y=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',sep.outputs['Y'],.027));dx=mathnode(n,l,'SUBTRACT',x,.5);dy=mathnode(n,l,'SUBTRACT',y,.5);r0=mathnode(n,l,'ADD',mathnode(n,l,'MULTIPLY',dx,dx),mathnode(n,l,'MULTIPLY',dy,dy));mask=mathnode(n,l,'LESS_THAN',r0,.022);mx=n.new('ShaderNodeMixRGB');l.new(mask,mx.inputs[0]);mx.inputs[1].default_value=(.11,.11,.12,1);mx.inputs[2].default_value=(.025,.025,.025,1);l.new(mx.outputs[0],b.inputs['Base Color'])
 mats.append(m)
def mesh(name,V,F,M,mats):
 me=bpy.data.meshes.new(name);me.from_pydata([[x,-z,y] for x,y,z in V],[],F.tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',M.astype('i4'));obj=bpy.data.objects.new(name,me);s.collection.objects.link(obj);return obj
interior=mesh('1609 actual 118F single-skin candidate',A['vertices'],A['triangles'],A['material_ids'],mats)
# Three distant iconic real bridges, rough source-informed physical color.
B=np.load(D/'distant-river-bridges-mesh.npz');br=json.load(open(D/'distant-river-bridges-public.json'));pm=[(.38,.39,.41),(.60,.06,.058),(.52,.53,.56),(.71,.73,.74),(.1,.12,.13),(.80,.81,.78),(.56,.57,.58),(.4,.4,.4)];bmats=[basic('1609 distant bridge '+str(i),c,.59,.12)for i,c in enumerate(pm)]
bridge=mesh('1609 mapped distant bridges',B['vertices'],B['triangles'],B['material_ids'],bmats)
# Actual north sign redrawn as transparent decal; no source pixels used.
T=np.load(D/'north-118f-sign-decal.npz');m=basic('1609 original bilingual gallery north sign',(.1,.48,.48),.6);n=m.node_tree.nodes;l=m.node_tree.links;uv=n.new('ShaderNodeTexCoord');tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(D/'north-118f-sign.png'));tx.extension='CLIP';l.new(uv.outputs['UV'],tx.inputs['Vector']);em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.95;tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(tx.outputs['Alpha'],mx.inputs[0]);l.new(tr.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],n.get('Material Output').inputs[0]);sign=mesh('1609 transparent rendered north signage',T['vertices'],T['triangles'],np.zeros(2,'i4'),[m]);uv=sign.data.uv_layers.new(name='sign UV');uv.data.foreach_set('uv',T['uv'][T['triangles']].astype('f4').ravel())
# Overcast view exposure from physical ambient sky, no photographic skybox.
s.cycles.samples=14;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.065;s.render.resolution_x=768;s.render.resolution_y=576;s.render.use_persistent_data=False
w=s.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.70,.77,.88,1);w.inputs[1].default_value=.9
for obj in bpy.context.scene.objects:
 if obj.hide_render:
  try:obj.hide_set(True)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();records={}
for key,case in q['cameras'].items():
 c=np.array(case['cameraWorldM']);fw=np.array(case['forwardWorld']);fw[1]=0.;fw/=np.linalg.norm(fw);u=world(fw).normalized();start=world(c);hit,point,nn,i,obj,_=s.ray_cast(dg,start,u,distance=120);rec={'firstVisibleObject':obj.name if hit else 'no-hit','firstDistanceM':float((point-start).length)if hit else None,'firstMaterial':obj.data.polygons[i].material_index if hit and obj.type=='MESH' and i<len(obj.data.polygons) else None};hit2,pt2,nn2,j,obj2,_=s.ray_cast(dg,world(c),Vector((0,0,-1)),distance=2.2);rec['floorFirstVisibleObject']=obj2.name if hit2 else 'no-hit';records[key]=rec
rep={'hostScopedRemovedFaces':clip,'exactOldHidden':hidden,'cameraRayTests':records,'interiorTriangles':len(A['triangles']),'bridgeTriangles':len(B['triangles']),'limits':'Candidate actual scene; room height and per-panel design from primary sources; city detail and host exterior incomplete; no verified as-built or route.'};(O/'audit-1609-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['north-near','northwest-wide','east-near'];rows=[]
for key in keys:
 ca=q['cameras'][key];C0=np.array(ca['cameraWorldM']);fw=np.array(ca['forwardWorld']);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36/(2*math.tan(math.radians(ca['horizontalFovDeg'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'actualRender':True,'cameraWorldM':C0.tolist(),'seconds':time.time()-t});(O/'report-1609-public.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
