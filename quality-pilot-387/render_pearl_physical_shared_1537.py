"""Candidate physical Pearl tower + lower podium heights in shared city.
Render actual ring eye-height, source-matched aerial and gallery view.
Source-constrained geometry, estimate surface lighting; not a finished
experience. Original composed scene never saved or overwritten."""
import bpy,bmesh,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';j=p/'journey-expansion-1493';src=(p/'render_pearl_ring_1525.py').read_text();exec(compile(src.split("cases=['aerial-day'")[0],'shared_city_ring','exec'))
td=j/'pearl-tower-physical-1536';T=json.load(open(td/'pearl-tower-1536-public.json'));A0=np.load(td/'pearl-tower-1536-mesh.npz');out=td/'actual-1537';out.mkdir(exist_ok=True)
# Hide only old Pearl shell + old support geometry in candidate scene.
hidden=[]
for ob in bpy.data.objects:
 if ob.name=='measured pearlLandmark' or ob.name.startswith('Pearl support pier'):
  ob.hide_render=True;hidden.append(ob.name)
# Correct lower retail foreground candidate heights, retain footprint.
roofs=json.load(open(j/'ring-foreground-roofs-1535/ring-foreground-roofs-1535-public.json'))['roofs']
roofmat=basic('1537 planted retail roof',(.16,.26,.10),.91);white=basic('1537 light pavilion roof',(.66,.67,.63),.68);walls=basic('1537 low retail glass and stone',(.27,.36,.36),.29,.12)
for rr0 in roofs:
 ob=bpy.data.objects['solid east context '+rr0['id']];me=ob.data.copy();ob.data=me;v=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',v);v=v.reshape(-1,3);lo=float(v[:,2].min());hi=float(v[:,2].max());v[:,2]=lo+(v[:,2]-lo)*(float(rr0['candidateRoofY'])-lo)/(hi-lo);me.vertices.foreach_set('co',v.ravel());me.update();me.materials.clear();me.materials.append(walls);me.materials.append(roofmat if rr0['color'].startswith('green')else white)
 for q in me.polygons:
  if all(v[k,2]>float(rr0['candidateRoofY'])-.03 for k in q.vertices):q.material_index=1
 print('1537 roof',ob.name,'old',hi,'new',float(v[:,2].max()),flush=True)
# Avoid old near-geometry glow from textures as much as possible. New
# structure has actual modeled windows, no painted facade projection.
pal=[(.48,.46,.42),(.54,.56,.57),(.17,.045,.065),(.23,.065,.085),(.11,.029,.045),(.12,.20,.20),(.54,.56,.58),(.72,.73,.74),(.37,.38,.37),(.16,.065,.05),(.78,.81,.84),(.8,.93,.92),(.57,.59,.60),(.5,.055,.045),(.33,.32,.30),(.45,.12,.42),(.67,.48,.16),(.29,.34,.30)]
mm=[]
for i,c0 in enumerate(pal):
 m=basic('1537 tower material %02d'%i,c0,.78 if i in [0,8,14,17]else .30 if i in [1,6,7,12,13,16]else .22,.40 if i in [1,6,7,12,13,16]else .05);bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Transmission Weight'].default_value=.22 if i in [2,3,4,5,9]else .98 if i==11 else 0.;bs.inputs['IOR'].default_value=1.48;mm.append(m)
# Real surface scale: nonuniform concrete weathering and subtle grain.
m0=mm[0];n=m0.node_tree.nodes;l=m0.node_tree.links;bs=n.get('Principled BSDF');g0=n.new('ShaderNodeNewGeometry');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=.65;noise.inputs['Detail'].default_value=4;l.new(g0.outputs['Position'],noise.inputs['Vector']);mix=n.new('ShaderNodeMixRGB');l.new(noise.outputs['Fac'],mix.inputs[0]);mix.inputs[1].default_value=(.36,.34,.30,1);mix.inputs[2].default_value=(.53,.51,.47,1);l.new(mix.outputs[0],bs.inputs['Base Color']);gn=n.new('ShaderNodeTexNoise');gn.inputs['Scale'].default_value=24;gn.inputs['Detail'].default_value=2;l.new(g0.outputs['Position'],gn.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.024;bump.inputs['Strength'].default_value=.14;l.new(gn.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
# Mesh data: faces variable triangle/quad, fast mesh from_pydata. Use
# computed smooth normals on concrete/sphere surfaces, sharp frames.
V=A0['V'];xyz=np.stack([V[:,0],-V[:,2],V[:,1]],1);F0=A0['F'];F=[tuple(x[x>=0])for x in F0];me=bpy.data.meshes.new('1537 full metric tower mesh');me.from_pydata(xyz.tolist(),[],F);me.update()
for m in mm:me.materials.append(m)
me.polygons.foreach_set('material_index',A0['M'].astype('i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update()
for poly in me.polygons:
 if poly.material_index in [0,1,2,3,4,12,13]:poly.use_smooth=True
ob=bpy.data.objects.new('1537 candidate complete physical Pearl tower',me);s.collection.objects.link(ob)
# Re-anchor gallery to the same nominal base datum and new tower axis.
gal=bpy.data.objects['1499 gallery'];old=np.array([883.4889083593732,261.5576844624626,-251.6992518569958]);new=np.array([T['axisXZ'][0],T['galleryFloorY'],T['axisXZ'][1]]);delta=new-old;gal.location=world(delta)
gm=gal.data.materials;gbs=gm[0].node_tree.nodes.get('Principled BSDF');gbs.inputs['Base Color'].default_value=(.80,.95,.95,1);gbs.inputs['Roughness'].default_value=.028
wbs=gm[1].node_tree.nodes.get('Principled BSDF');wbs.inputs['Base Color'].default_value=(.90,.98,.97,1);wbs.inputs['Roughness'].default_value=.036
gbs=gm[3].node_tree.nodes.get('Principled BSDF');gbs.inputs['Base Color'].default_value=(.38,.42,.43,1);gbs.inputs['Metallic'].default_value=.82;gbs.inputs['Roughness'].default_value=.22
# Actual source shows broad gray sill and paired bolted steel clamps.
# Batch independent clamps so no per-object update cost.
verts=[];faces=[]
def local_box(C0,u,v,w):
 k=len(verts);verts.extend([(C0+a*u+b*v+c*w).tolist()for a,b,c in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]);faces.extend([tuple(k+i for i in q)for q in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
for t in np.arange(72)*2*np.pi/72:
 radial=np.array([math.cos(t),0.,math.sin(t)]);tan=np.array([-math.sin(t),0.,math.cos(t)]);up0=np.array([0.,1.,0.]);rout=150/(2*np.pi)
 for y0 in [new[1]+.42,new[1]+1.70]:
  for s0 in [-1,1]:
   C0=new+radial*(rout-.026)+tan*s0*.105+up0*(y0-new[1]);local_box(C0,radial*.055,tan*.070,up0*.038)
me2=bpy.data.meshes.new('1537 paired clamp geometry');vv=np.array(verts);me2.from_pydata(np.stack([vv[:,0],-vv[:,2],vv[:,1]],1).tolist(),[],faces);me2.update();me2.materials.append(mm[7]);clamp=bpy.data.objects.new('1537 stainless paired clamps',me2);s.collection.objects.link(clamp)
print('1537 physical tower',len(xyz),len(F),'gallery shift',delta.tolist(),flush=True)
# Same approximate source aerial camera. Open old shell only for lower
# observation optical aperture; physical roof correction checked by ray.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();C0=world(fit['cameraCandidateXYZ']);ob.hide_render=True
counts={}
for t in np.linspace(0,2*np.pi,361)[:-1]:
 for rad in [R0-3.5,R0,R0+3.5]:
  Q=world([cx+rad*math.cos(t),Y+.025,cz+rad*math.sin(t)]);u=Q-C0;L=u.length;u.normalize();a=C0.copy();hit=False
  for k in range(25):
   ok,pt,no,fi,ob0,_=s.ray_cast(dg,a,u,distance=max(.05,(Q-a).length+1.5))
   if not ok:break
   if ob0.hide_render:a=pt+u*.035;continue
   hit=True;label='ring_or_ring_connector'if ob0.name.startswith('1525 actual mapped ring')else ob0.name;break
  if not hit:label='no_hit'
  counts[label]=counts.get(label,0)+1
ob.hide_render=False
audit={'sameTargetSamples':1080,'correctedFirstVisibleCounts':counts,'priorAudit':json.load(open(j/'pearl-ring-physical-1523/ring-occlusion-1533-public.json'))['firstVisibleObjectCounts'],'lowerApertureApproximate':True};(out/'occlusion-1537-public.json').write_text(json.dumps(audit,indent=2));print('1537 aerial ray audit',audit,flush=True)
# Source-matched actual view near tower, plus normal standing walk view,
# high gallery view and aerial. Use illustrative lighting; selected
# sources require independent comparison before promotion.
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.065;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100
nightEm={0:((.82,.034,.53),.34),1:((.18,.13,.23),.10),2:((.28,.013,.11),.25),3:((.5,.025,.16),.24),4:((.3,.012,.13),.2),9:((.82,.027,.48),.4),10:((.93,.96,1),4.0),12:((.51,.24,.35),.23),13:((.76,.015,.026),.40),15:((.6,.12,.8),1.4),16:((1.,.67,.14),1.8)}
def mode(night):
 b=s.world.node_tree.nodes.get('Background')
 if night:b.inputs[0].default_value=(.08,.10,.17,1);b.inputs[1].default_value=.24;sunobj.hide_render=True
 else:b.inputs[0].default_value=(.66,.77,.92,1);b.inputs[1].default_value=.8;sunobj.hide_render=False
 for i,m in enumerate(mm):
  q=m.node_tree.nodes.get('Principled BSDF');col,strength=nightEm.get(i,((0,0,0),0.))
  q.inputs['Emission Color'].default_value=(*col,1);q.inputs['Emission Strength'].default_value=strength if night else 0.
cases=['aerial-day','ring-eye-day','ring-eye-night','glass-down-new-day','glass-west-new-day'];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else cases
rows=[]
for key in cases:
 if key not in keys:continue
 cam=s.camera;mode(key.endswith('night'));ob.hide_render=(key=='aerial-day')
 if key=='aerial-day':
  C1=np.array(fit['cameraCandidateXYZ']);fw=np.array(fit['cameraForwardCandidate']);lens=36*fit['parameters'][5]*35/35.7;sy=fit['parameters'][6]/1000.;roll=fit['parameters'][4]
 elif key.startswith('ring-eye'):
  # Same physical ring walk location as prior, aim to show actual full
  # structure and green-roof retail areas rather than clip top.
  C1=np.array([cx-R0,Y+1.65,cz]);direction=np.array([new[0],135.,new[2]])-C1;fw=direction/np.linalg.norm(direction);lens=23.;sy=0.;roll=0.;s.render.resolution_x=768;s.render.resolution_y=768
 else:
  t=math.pi;C1=np.array([new[0]+r*math.cos(t),new[1]+1.65,new[2]+r*math.sin(t)]);radial=-1 if key.startswith('glass-down')else 1;dy=-2.65 if radial==-1 else -.20;fw=np.array([radial*math.cos(t),dy,radial*math.sin(t)]);fw/=np.linalg.norm(fw);lens=36/(2*math.tan(math.radians(78)/2));sy=0.;roll=0.;s.render.resolution_x=768;s.render.resolution_y=576
 cam.location=world(C1);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.rotation_euler.rotate_axis('Z',roll);cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=lens;cam.data.shift_x=0.;cam.data.shift_y=sy;cam.data.clip_end=20000;bpy.context.view_layer.update()
 f=out/(key+'.png');s.render.filepath=str(f);start=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
 row={'case':key,'cameraWorldM':C1.tolist(),'actualRender':True,'seconds':time.time()-start,'newTower':key!='aerial-day','renderNightIllustrativeTowerLighting':key.endswith('night'),'limits':'Physical metric candidate, not selected original route, not a photorealism claim. Podium height weakly constrained; ring context buildings/ground still simplified. Gallery base datum approximate.'};rows.append(row);(out/(key+'-report.json')).write_text(json.dumps(row,indent=2));(out/'report-1537-public.json').write_text(json.dumps(rows,indent=2));print('1537 actual',row,flush=True)
