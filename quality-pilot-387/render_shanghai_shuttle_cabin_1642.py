"""Render actual local passenger shuttle snapshots, with original PBR
materials and approximate light placements informed by vendor imagery.
No actual controller, exact car dimensions or registered 118F exit claim."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'shanghai-observation-shuttle-cabin-candidate';H=J/'shanghai-118f-fixture-materials-candidate';O=D/'actual-1642-shuttle';O.mkdir(exist_ok=True)
C=json.load(open(D/'cabin-materials-public.json'));T=json.load(open(H/'materials-public.json'));G=json.load(open(D/'cabin-geometry-public.json'));S=json.load(open(D/'visual-snapshot-public.json'));views={q['name']:q for q in S['views']};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['B2-threshold-close','cabin-ceiling-monitor-upward','cabin-closed-looking-front'];rows=[]
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
def buildmat(i,q,base,frame,historical):
 m=bpy.data.materials.new(q['name']);m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF');uv=N.new('ShaderNodeTexCoord');b.inputs['Base Color'].default_value=(*q.get('baseColorLinear',[.18,.18,.18]),1);rough=q.get('roughness',.45);b.inputs['Roughness'].default_value=rough if isinstance(rough,(float,int))else .35;b.inputs['Metallic'].default_value=float(q.get('metallic',0.));b.inputs['Coat Weight'].default_value=float(q.get('coatWeight',0.));b.inputs['Coat Roughness'].default_value=float(q.get('coatRoughness',.25))
 def tex(name,cs):
  t=N.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(base/name),check_existing=True);t.image.colorspace_settings.name=cs;t.extension='REPEAT';L.new(uv.outputs['UV'],t.inputs['Vector']);return t
 if q.get('albedo'):L.new(tex(q['albedo'],'sRGB').outputs[0],b.inputs['Base Color'])
 if q.get('rough'):L.new(tex(q['rough'],'Non-Color').outputs[0],b.inputs['Roughness'])
 if q.get('metal')and isinstance(q['metal'],str):L.new(tex(q['metal'],'Non-Color').outputs[0],b.inputs['Metallic'])
 if q.get('normal'):
  nm=N.new('ShaderNodeNormalMap');nm.inputs['Strength'].default_value=.68;L.new(tex(q['normal'],'Non-Color').outputs[0],nm.inputs['Color']);L.new(nm.outputs['Normal'],b.inputs['Normal'])
 if q.get('frames'):
  frames=q.get('frames119f',q['frames'])if historical else q['frames'];x=tex(frames[frame%len(frames)],'sRGB');L.new(x.outputs[0],b.inputs['Base Color']);L.new(x.outputs[0],b.inputs['Emission Color']);b.inputs['Emission Strength'].default_value=q.get('emissionStrength',1.0)
 elif q.get('emission'):
  L.new(tex(q['emission'],'sRGB').outputs[0],b.inputs['Emission Color']);b.inputs['Emission Strength'].default_value=q.get('emissionStrength',.5)
 elif q.get('emissionStrength'):
  if q.get('albedo'):L.new(tex(q['albedo'],'sRGB').outputs[0],b.inputs['Emission Color'])
  else:b.inputs['Emission Color'].default_value=(*q.get('baseColorLinear',[.2,.2,.2]),1)
  b.inputs['Emission Strength'].default_value=q['emissionStrength']
 return m
for key in keys:
 assert key in views,key;bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;q=views[key];a=np.load(D/q['snapshot']);V=a['vertices'];F=a['triangles'];M=a['material_ids'];U=a['vertex_uv'];unique=sorted(int(x)for x in np.unique(M));index={m:i for i,m in enumerate(unique)};mats=[];hist=q['snapshot'].startswith('119f');frame=9 if 'closed' in q['snapshot'] else 0
 for i in unique:
  matq=T[str(i-100)]if i>=100 else C[str(i)];mats.append(buildmat(i,matq,H if i>=100 else D,frame,hist))
 me=bpy.data.meshes.new('1642 local hall+cabin');me.from_pydata([tuple(world(v))for v in V],[],F.tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.array([index[int(m)]for m in M],'i4'));uv=me.uv_layers.new(name='authored local UV');uv.data.foreach_set('uv',U[F].astype('f4').ravel());ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob)
 def area(name,xyz,power,color,size,aim=(0,-1,0)):
  l=bpy.data.lights.new(name,'AREA');l.energy=power;l.color=color;l.shape='DISK';l.size=size;o=bpy.data.objects.new(name,l);s.collection.objects.link(o);o.location=world(xyz);o.rotation_euler=world(aim).to_track_quat('-Z','Y').to_euler();return o
 # Actual positions refer to geometry estimates derived from the supplier
 # photograph; lumens are tuned approximate visual illumination, not measured.
 for k,v in enumerate(G['lightPositionsLocalM']):area('estimated cabin warm recess %02d'%k,[v[0],v[1]-.018,v[2]],8.,(1.,.83,.61),.065)
 for x in [-3.2,-1.6,0.,1.6,3.2]:
  for z in [1.05,3.9]:area('estimated adjacent hall recess',[x,3.16,z],20.,(1.,.92,.81),.14)
 if 'open' in q['snapshot']:area('approximate unmodeled lobby bounce',[0.,1.65,5.2],75.,(.79,.87,1.),4.,(0,0,-1.))
 # Thin low-energy cool diffuse area corresponding to the overhead screen.
 area('approximate overhead display bounce',[0.,2.39,-1.1],3.,(.22,.51,1.),.75)
 s.world=bpy.data.worlds.new('low interior environment');s.world.use_nodes=True;s.world.node_tree.nodes.get('Background').inputs[0].default_value=(.025,.03,.04,1);s.world.node_tree.nodes.get('Background').inputs[1].default_value=.35
 camd=bpy.data.cameras.new('1642 local eye');cam=bpy.data.objects.new(camd.name,camd);s.collection.objects.link(cam);s.camera=cam;cam.location=world(q['camera']);cam.rotation_euler=world(q['forwardWorld']).to_track_quat('-Z','Y').to_euler();camd.sensor_width=36.;camd.lens=36/(2*math.tan(math.radians(q['hfovDeg'])/2));camd.clip_end=100.;camd.clip_start=.035
 bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();hit,pt,n,i,oo,_=s.ray_cast(dg,cam.location,Vector((0,0,-1)),distance=2.0);floor={'hit':bool(hit),'object':oo.name if hit else None,'floorY':float(pt.z)if hit else None,'cameraFloorDistanceM':float((pt-cam.location).length)if hit else None}
 s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.055;s.cycles.max_bounces=7;s.cycles.diffuse_bounces=3;s.cycles.glossy_bounces=4;s.render.resolution_x=810;s.render.resolution_y=540;s.render.resolution_percentage=100;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'snapshot':q['snapshot'],'historical119F':hist,'cameraLocalM':q['camera'],'actualCameraFloorRay':floor,'geometryTriangles':len(F),'seconds':time.time()-t,'actualRender':True});(O/'shuttle-1642-actual-public.json').write_text(json.dumps({'renders':rows,'limits':'Standalone local vendor-reference-informed visual typology. Exact car proportions/light output/current UI and registered 118F exit unknown. Original abstract screens only; no actual control system or actual vendor artwork.'},indent=2));print(rows[-1],flush=True)
