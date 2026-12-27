"""Restore detailed earlier historically modeled context, replacing matching mapped proxy faces.
Original world coordinates preserved. Only named old OSM footprint regions replace generic proxy.
Actual matched-source-approximate night and translated eye, and dusk/day shared geometry first.
"""
import bpy,bmesh,json,numpy as np,sys,time,math,hashlib,shutil
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-recovered-historic-context-1939';O=J/'signal-reintegrated-context-1941';O.mkdir(exist_ok=True)
R=json.load(open(A/'export-historic-context-public.json'));S=json.load(open(J/'signal-night-calibrated-1934/night-manual-upperpath-public.json'));E=json.load(open(J/'signal-night-city-lighting-1927/night-city-lighting-public.json'));mode=sys.argv[-1];assert mode in ('day','dusk','night')
scene=bpy.context.scene;c=scene.camera
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(v):return np.array([v.x,v.z,-v.y])
def inside_pad(points,poly,pad=.30):
 P=np.asarray(poly,float);z=np.zeros(len(points),bool);d=np.full(len(points),np.inf)
 for a,b in zip(P,np.roll(P,-1,axis=0)):
  v=b-a;T=points-a;h=np.clip((T@v)/(v@v),0,1);d=np.minimum(d,np.linalg.norm(T-h[:,None]*v,axis=1))
  # Crossing on xz plane.
  test=(a[1]>points[:,1])!=(b[1]>points[:,1]);vx=(b[0]-a[0])*(points[:,1]-a[1])/(b[1]-a[1]+1e-30)+a[0];z^=test&(points[:,0]<vx)
 return z|(d<=pad)
# Exact source OSM footprint hulls recovered with the old scene, not broad arbitrary map boxes.
proxy=bpy.data.objects['1651 mapped city proxy context'];me=proxy.data.copy();proxy.data=me;V=np.asarray([xyz(proxy.matrix_world@v.co)for v in me.vertices]);P=np.asarray([V[list(f.vertices)].mean(0)[[0,2]] for f in me.polygons]);drop=np.zeros(len(P),bool);removed={}
for k,q in R['groups'].items():
 poly=q['originalProxyFootprintXZ'];assert len(poly)>=3
 m=inside_pad(P,poly,.35);removed[k]=int((m&~drop).sum());drop|=m
assert int(drop.sum())==36,(int(drop.sum()),removed) # actual preflight matched only one old proxy
bm=bmesh.new();bm.from_mesh(me);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[i]for i in np.flatnonzero(drop)],context='FACES');bm.to_mesh(me);bm.free();me.update()
before_count=len(P);after_count=len(me.polygons);assert before_count-after_count==int(drop.sum())
col=bpy.data.collections.new('1941 recovered exact historical skyline context');scene.collection.children.link(col)
selected={n for q in R['groups'].values()for n in q['objectNames']}
assert not any(bpy.data.objects.get(n)for n in selected),'Unexpected duplicate named recovered mesh'
with bpy.data.libraries.load(str(A/'recovered-historic-context-1940.blend'),link=False)as(f,b):
 b.objects=[n for n in f.objects if n in selected]
assert len(b.objects)==len(selected)
for ob in b.objects:
 assert ob and ob.type=='MESH';col.objects.link(ob);ob.hide_render=False;ob.hide_viewport=False;ob.hide_set(False)
bpy.context.view_layer.update()
materials=set(m for o in col.objects for m in o.data.materials if m and m.use_nodes)
# Restore prior existing 458/483/504/923 observed-mode weights on the recovered materials.
# This is deliberately bounded to the new context, not selected current scene materials.
vals={}
for m in materials:
 for n in m.node_tree.nodes:
  if n.type!='VALUE':continue
  name=n.name;v=None
  if name=='Near west dusk toggle 458' or name=='Corrected west landmark dusk toggle 483' or name=='Northern observed dusk toggle 463':v=float(mode=='dusk')
  elif name in ('Near west day toggle 458','Northern observed day toggle 472','603 observed day architecture toggle','580 day north observed facade toggle','840 native day fixed facade','617 true day radiance','777 inferred day facade albedo'):v=float(mode=='day')
  elif name=='Customs measured lit dial toggle 483':v=float(mode!='day')
  elif name.startswith('584 night north observed facade toggle') or name=='660 night only':v=float(mode=='night')
  elif name.startswith('disabled old moved') or name=='840 suppressed old warped day projection':v=0.
  elif name in ('617 true dusk radiance','623 actual dusk roof radiance','636 actual podium dusk'):v=float(mode=='dusk')
  elif name=='617 night masonry glow':v=.25 if mode=='night' else 0.
  elif name=='623 night architectural glow':v=.18 if mode=='night' else 0.
  elif name=='636 podium night illumination':v=.20 if mode=='night' else 0.
  elif name=='628 calibrated dusk stone':v=.78 if mode=='dusk' else 0.
  elif name=='650 column dusk observed tone':v=.60 if mode=='dusk' else 0.
  elif name=='650 column night stone wash':v=.20 if mode=='night' else 0.
  elif name=='657 native facade dusk':v=.95 if mode=='dusk' else 0.
  elif name.startswith('679 ') and name.endswith(' dusk'):v=float(n.get('targetDuskWeight',.9))if mode=='dusk'else 0.
  elif name=='679 inferred night wash':v=float(n.get('nightWeight',.3))if mode=='night'else 0.
  elif name.startswith('682 observed '):v=float(n.get('modeWeight',.8))if name.endswith(mode)else 0.
  elif name=='687 inferred night wash':v=float(n.get('nightWeight',.5))if mode=='night'else 0.
  elif name=='687 observed dusk':v=.85 if mode=='dusk'else 0.
  elif name.startswith('700 observed '):v=float(n.get('modeWeight',.85))if name.endswith(mode)else 0.
  elif name=='700 inferred night wash':v=float(n.get('nightWeight',.12))if mode=='night'else 0.
  elif name=='714 observed dusk':v=.94 if mode=='dusk'else 0.
  elif name=='714 inferred night':v=.16 if mode=='night'else 0.
  elif name=='781 observed daylight only':v=.8 if mode=='day'else 0.
  elif name=='783 observed night only':v=.86 if mode=='night'else 0.
  elif name.startswith('796 observed '):v=float(n.get('modeWeight',.7))if name.endswith(mode)else 0.
  elif name=='796 inferred night':v=float(n.get('nightWeight',.1))if mode=='night'else 0.
  if v is not None:n.outputs[0].default_value=v;vals[name]=v
# Prior mapped White Magnolia envelope retained, only source-inspired vertical façade material.
tower=bpy.data.objects['solid north context 442978949'];tv=np.asarray([xyz(tower.matrix_world@v.co)for v in tower.data.vertices]);bottom,top=tv[:,1].min(),tv[:,1].max();assert top-bottom>310
mt=bpy.data.materials.new('1941 Magnolia fixed physical curtain wall and mode lighting');mt.use_nodes=True;n=mt.node_tree.nodes;l=mt.node_tree.links;pr=n.get('Principled BSDF')
pr.inputs['Base Color'].default_value=(.035,.065,.085,1);pr.inputs['Roughness'].default_value=.30;pr.inputs['Metallic'].default_value=.32
geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);Z=sep.outputs['Z'];X=sep.outputs['X'];Y=sep.outputs['Y']
def op(k,a,b=0):
 e=n.new('ShaderNodeMath');e.operation=k
 for i,v in enumerate((a,b)):
  if isinstance(v,(int,float,np.floating)):e.inputs[i].default_value=float(v)
  else:l.new(v,e.inputs[i])
 return e.outputs[0]
def mix(a,b,f):
 e=n.new('ShaderNodeMixRGB');l.new(f,e.inputs[0])
 for i,v in enumerate((a,b),1):
  if isinstance(v,tuple):e.inputs[i].default_value=v
  else:l.new(v,e.inputs[i])
 return e.outputs[0]
# Prior actual-source morphology from CP1133: floor pitch4.8409m,
# crown band18.601m, lower unlit zone64.10m; actual photo blue patterns time varying.
row=op('FRACT',op('DIVIDE',op('SUBTRACT',Z,float(bottom)),4.840909));rowLine=op('GREATER_THAN',row,.82);column=op('FRACT',op('DIVIDE',op('ADD',X,Y),1.65));vertical=op('LESS_THAN',column,.11);basePattern=op('MAXIMUM',rowLine,op('MULTIPLY',vertical,.45))
base=mix((.035,.068,.09,1),(.16,.19,.21,1),basePattern);l.new(base,pr.inputs['Base Color'])
if mode=='night':
 stage=op('MULTIPLY',op('GREATER_THAN',Z,float(bottom+64.1)),op('LESS_THAN',Z,float(top-18.601)));crown=op('GREATER_THAN',Z,float(top-18.601))
 bands=op('GREATER_THAN',op('FRACT',op('DIVIDE',op('SUBTRACT',Z,float(top-18.601)),18.601/6)),.67)
 sweep=op('GREATER_THAN',op('SINE',op('ADD',op('MULTIPLY',Z,.056),op('MULTIPLY',X,.071))),.68)
 color=mix((.018,.055,.27,1),(.22,.36,.76,1),sweep);color=mix(color,(.91,.67,.23,1),crown)
 bodyStrength=op('MULTIPLY',stage,op('ADD',.45,op('MULTIPLY',basePattern,1.25)));crownStrength=op('MULTIPLY',crown,op('ADD',.2,op('MULTIPLY',bands,1.6)));l.new(color,pr.inputs['Emission Color']);l.new(op('ADD',bodyStrength,crownStrength),pr.inputs['Emission Strength'])
tower.data.materials.clear();tower.data.materials.append(mt)
# Distant world-fixed architectural illumination as approximate amber physical wash.
# Source-inspired, not surveyed fixture locations; only added for night; mesh geometry untouched.
if mode=='night':
 lightCol=bpy.data.collections.new('1941 recovered context approximate architectural night lights');scene.collection.children.link(lightCol)
 for k in ['178408816','178408821','178408827','178407325','178407318','178405872']:
  q=R['groups'][k];lo,hi=np.array(q['actualWorldMeshBounds']);fp=np.asarray(q['originalProxyFootprintXZ']);center=fp.mean(0);z0,z1=fp[:,1].min(),fp[:,1].max();x=fp[:,0].max()
  for i,z in enumerate(np.linspace(z0+3,z1-3,int(max(2,min(5,(z1-z0)/12))))):
   p=[float(x+6),-.3,float(z)];t=[float(x-1),float(min(hi[1]-3,23)),float(z)];L=bpy.data.lights.new(f'1941 inferred heritage facade wash {k}-{i}','SPOT');L.energy=4200.;L.color=(1.,.55,.16);L.spot_size=np.radians(58);L.spot_blend=.85;L.shadow_soft_size=.8
   ob=bpy.data.objects.new(L.name,L);lightCol.objects.link(ob);ob.location=w(p);ob.rotation_euler=(w(t)-ob.location).to_track_quat('-Z','Y').to_euler()
# Shared object geometry hashes for later mode parity check.
hashes={}
for ob in col.objects:
 vs=np.asarray([tuple(v.co)for v in ob.data.vertices],dtype='<f4');fs=np.asarray([i for f in ob.data.polygons for i in f.vertices],dtype='<i4');hashes[ob.name]=hashlib.sha256(vs.tobytes()+fs.tobytes()+np.asarray(ob.matrix_world,dtype='<f4').tobytes()).hexdigest()
rep={'limits':'Earlier 959 recovered exact physical geometry and private packed textures, selected named source OSM footprints replace matching current aggregated proxy faces only. No walkable space changed; approximate night material/physical lighting from source evidence. Geometry unchanged between mode material variants. Corrected source pose is approximate, one reserved landmark; actual visual proof not exact image quality claim.','mode':mode,'removedProxyFaces':removed,'oldProxyFaces':before_count,'newProxyFaces':after_count,'restoredMeshes':len(col.objects),'restoredFaces':sum(len(o.data.polygons)for o in col.objects),'geometryHashes':hashes,'modeWeights':vals,'views':[]}
scene.render.resolution_percentage=100;scene.render.use_border=scene.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;scene.cycles.samples=24;scene.cycles.adaptive_threshold=.12;scene.cycles.use_denoising=False;scene.world.cycles.sampling_method='MANUAL';scene.world.cycles.sample_map_resolution=512;scene.cycles.use_light_tree=True;scene.render.use_simplify=True;scene.cycles.texture_limit_render='1024'
def render(label):
 scene.render.filepath=str(O/f'{mode}-{label}.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':label,'actualRenderSeconds':time.time()-t});(O/f'{mode}-restored-context-public.json').write_text(json.dumps(rep,indent=2));print(label,time.time()-t,flush=True)
if mode=='night':
 q=next(x for x in S['poses']if x['role']=='reserve appearance');x,y,z=q['cameraCentreXYZ'];c.location=w([x,y,z]);Q=np.asarray(q['worldToCamera']);M=np.array([[1,0,0],[0,0,-1],[0,1,0]]);c.rotation_euler=Matrix(np.column_stack([M@Q[0],-M@Q[1],-M@Q[2]])).to_euler();scene.render.resolution_x=800;scene.render.resolution_y=600;c.data.lens=36*q['focalAt1200']/1200;render('approx-source')
elif mode=='dusk':
 q=json.load(open(O/'north-context-reserve57-public.json'));c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();scene.render.resolution_x=q['W'];scene.render.resolution_y=q['H'];c.data.lens=36*q['F']/q['W'];render('reserve57')

q=next(q for q in E['views']if q['label']=='north'and q['candidate']=='baseline');C=np.asarray(q['eyeXYZ']);d=np.asarray(q['direction']);c.location=w(C);c.rotation_euler=(w(C+30*d)-c.location).to_track_quat('-Z','Y').to_euler();scene.render.resolution_x=960;scene.render.resolution_y=600;c.data.lens=36*620/1050;render('walking-north')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-restored-historic-context-1941.blend'))
