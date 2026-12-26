"""Actual physical ring scene in shared mapped environment.
Aerial matched-outline reference and translated eye-height camera.
Not proof of photo realism, and connector routes are approximate."""
import bpy,bmesh,json,math,numpy as np,time,sys
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'journey-expansion-1493/elevated-city-1506'
src=(p/'render_elevated_city_gallery_1512.py').read_text();exec(compile(src.split('cases=[')[0],'elevated_base','exec'))
qdir=d.parent/'pearl-ring-physical-1523';o=qdir/'actual-1530';o.mkdir(exist_ok=True);D=json.load(open(qdir/'ring-physical-1523-public.json'));A=np.load(qdir/'ring-physical-1523-mesh.npz');fit=json.load(open(d.parent/'pearl-ring-aerial-fit-1521/ring-aerial-fit-1521-public.json'))
bpy.data.objects['mapped far east land actual bank'].hide_render=True
# Approximate observed pink granite, matte silver/white steel, dark
# planted boxes and dense red-pink flowers; no source images stamped.
pal=[(.55,.43,.39),(.69,.71,.71),(.055,.041,.038),(.52,.54,.55),(.055,.14,.035),(.38,.018,.065),(.58,.035,.12),(.25,.025,.045),(.43,.43,.40),(.47,.36,.32),(.07,.05,.035)]
mat=[]
for i,c in enumerate(pal):
 m=basic('1525 ring material %d'%i,c,.80 if i in [0,4,5,6,7,8,9,10]else .36,.5 if i in [1,3]else 0.);mat.append(m)
# Meter-scale radial stone layout with fine roughness and pigment
# variation. Paving module size estimated, not surveyed.
m=mat[0];n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');geo=n.new('ShaderNodeNewGeometry');tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=24;tex.inputs['Detail'].default_value=3;l.new(geo.outputs['Position'],tex.inputs['Vector']);mix=n.new('ShaderNodeMixRGB');l.new(tex.outputs['Fac'],mix.inputs[0]);mix.inputs[1].default_value=(.40,.31,.27,1);mix.inputs[2].default_value=(.56,.45,.41,1);l.new(mix.outputs[0],b.inputs['Base Color'])
bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.018;bump.inputs['Strength'].default_value=.2;l.new(tex.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
# Shader-space tile grooves sized in meters: approximate modular surface.
sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);CX,CZ=D['centerXZ'];xx=mathnode(n,l,'SUBTRACT',sep.outputs['X'],CX);yy=mathnode(n,l,'ADD',sep.outputs['Y'],CZ);radius=mathnode(n,l,'SQRT',mathnode(n,l,'ADD',mathnode(n,l,'MULTIPLY',xx,xx),mathnode(n,l,'MULTIPLY',yy,yy)));ang=mathnode(n,l,'ARCTAN2',yy,xx)
a0=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',radius,.45));a1=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',mathnode(n,l,'MULTIPLY',ang,D['publishedDiameterM']/2),.9));joint=mathnode(n,l,'MAXIMUM',mathnode(n,l,'LESS_THAN',a0,.018),mathnode(n,l,'LESS_THAN',a1,.009));mx=n.new('ShaderNodeMixRGB');l.new(joint,mx.inputs[0]);l.new(mix.outputs[0],mx.inputs[1]);mx.inputs[2].default_value=(.22,.19,.17,1);l.new(mx.outputs[0],b.inputs['Base Color'])
# Batch quads; calculated normals for closed components.
xyz=np.stack([A['V'][:,0],-A['V'][:,2],A['V'][:,1]],1).astype('f4');F=A['F'].astype('i4');me=bpy.data.meshes.new('1525 mapped ring physical');me.vertices.add(len(xyz));me.vertices.foreach_set('co',xyz.ravel());me.loops.add(F.size);me.loops.foreach_set('vertex_index',F.ravel());me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*4);me.polygons.foreach_set('loop_total',np.full(len(F),4,'i4'));me.update(calc_edges=True)
for m in mat:me.materials.append(m)
me.polygons.foreach_set('material_index',A['M'].astype('i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update()
ob=bpy.data.objects.new('1525 actual mapped ring and candidate connectors',me);s.collection.objects.link(ob);print('1525 ring physical',len(xyz),len(F),flush=True)
# Audit down ray from normal walking-eye locations; render-hidden old
# shells skipped, separate ring surface test from actual shared scene.
cx,cz=D['centerXZ'];R0=D['publishedDiameterM']/2;Y=D['deckY'];bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
hits={}
for a in np.linspace(0,2*np.pi,73)[:-1]:
 for rr in [R0-3.5,R0,R0+3.5]:
  v0=world([cx+rr*math.cos(a),Y+1.65,cz+rr*math.sin(a)]);dir=Vector((0,0,-1))
  for _ in range(20):
   hit,pt,no,index,obj,mx=s.ray_cast(dg,v0,dir,distance=20)
   if not hit:break
   if not obj.hide_render:break
   v0=pt+dir*.035
  key=obj.name if hit else 'no hit';hits[key]=hits.get(key,0)+1
print('1525 ground ray',hits,flush=True)
# Sun as soft supporting light for the 2023 daylight match; no measured
# radiance. Use only as geometry/appearance prototype.
worldnode=s.world.node_tree.nodes.get('Background');worldnode.inputs[0].default_value=(.66,.77,.92,1);worldnode.inputs[1].default_value=.8
sun=bpy.data.lights.new('1525 overcast sun','SUN');sun.energy=1.1;sun.angle=math.radians(10);sun.color=(1,.91,.80);sunobj=bpy.data.objects.new('1525 daylight',sun);s.collection.objects.link(sunobj);sunobj.rotation_euler=(math.radians(28),math.radians(-35),math.radians(20))
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.065;s.render.resolution_x=768;s.render.resolution_y=512
cases=['aerial-day','eye-height-west-day','eye-height-east-day'];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else cases
rows=[]
for key in cases:
 if key not in keys:continue
 cam=s.camera
 if key=='aerial-day':
  # Fitted lower observation viewpoint is inside old opaque street-texture sphere.
  # Hide ONLY the legacy shell in this candidate optical-aperture test.
  bpy.data.objects['measured pearlLandmark'].hide_render=True
  C=np.array(fit['cameraCandidateXYZ']);fw=np.array(fit['cameraForwardCandidate']);fx=fit['parameters'][5]*35/35.7;cam.data.lens=36*fx;cam.data.shift_y=fit['parameters'][6]/1000.;roll=fit['parameters'][4]
 else:
  bpy.data.objects['measured pearlLandmark'].hide_render=False
  a=math.pi if key=='eye-height-west-day'else 0.;C=np.array([cx+R0*math.cos(a),Y+1.65,cz+R0*math.sin(a)]);target=np.array([883.49,42.,-251.7]);fw=target-C;fw/=np.linalg.norm(fw);cam.data.lens=36/(2*math.tan(math.radians(74)/2));cam.data.shift_y=0.;roll=0.
 cam.data.shift_x=0.;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.location=world(C);q=world(fw).to_track_quat('-Z','Y');cam.rotation_euler=q.to_euler();cam.rotation_euler.rotate_axis('Z',roll);cam.data.clip_end=20000;bpy.context.view_layer.update()
 f=o/(key+'.png');s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
 row={'case':key,'cameraWorldM':C.tolist(),'actualRender':True,'seconds':time.time()-t,'ringGroundRayHits':hits,'limits':'Physical candidate bridge and broad city; geometry/materials partially estimated, no survey of exact connectors, flower plants approximated. Aerial camera fitted approximately, not independent pose; old opaque tower shell temporarily removed only for lower-deck aperture test.'};rows.append(row);(o/(key+'-report.json')).write_text(json.dumps(row,indent=2));(o/'report-1525-public.json').write_text(json.dumps(rows,indent=2));print('1525 actual',row,flush=True)
