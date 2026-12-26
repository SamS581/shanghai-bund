"""A standalone, memory-bounded mapped night city candidate at the fixed
50mm independently held-out archival camera pose. No prior daytime
photographic shaders/overlaid skyline, no source photo projected into the
render. Historical relative lighting cues, modern mapped geometry; not an
exact 2019 or 2026 current light program or route/access claim."""
import bpy,numpy as np,json,time,math,sys,bmesh
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';E=J/'elevated-city-1506';O=J/'shanghai-118f-compact-night-1644';O.mkdir(exist_ok=True);B0=J/'shanghai-118f-night-pose-1640/archive-camera-light-targets-public.json';cal=json.load(open(B0));C=cal['calibration'];bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene

def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
def lin(c):
 c=np.array(c);return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def basic(name,color,rough=.55,metal=0.,em=None,strength=0.):
 m=bpy.data.materials.new('1644 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if em is not None:b.inputs['Emission Color'].default_value=(*em,1);b.inputs['Emission Strength'].default_value=strength
 m.cycles.emission_sampling='NONE';return m
def mn(n,l,op,a,b=None):
 x=n.new('ShaderNodeMath');x.operation=op
 for i,v in enumerate([a,b]):
  if v is None:continue
  if isinstance(v,(float,int,np.number)):x.inputs[i].default_value=float(v)
  else:l.new(v,x.inputs[i])
 return x.outputs[0]
# Approximate dark airlight only on camera and transmission rays; preserves
# real geometric parallax and prevents the daylight old city color problem.
grp=bpy.data.node_groups.new('1644 approximate dark night airlight','ShaderNodeTree');grp.interface.new_socket(name='Surface',in_out='INPUT',socket_type='NodeSocketShader');grp.interface.new_socket(name='Result',in_out='OUTPUT',socket_type='NodeSocketShader');N=grp.nodes;L=grp.links;inp=N.new('NodeGroupInput');out=N.new('NodeGroupOutput');geo=N.new('ShaderNodeNewGeometry');dst=N.new('ShaderNodeVectorMath');dst.operation='DISTANCE';L.new(geo.outputs['Position'],dst.inputs[0]);dst.inputs[1].default_value=world(C['cameraWorldXYZ']);d=mn(N,L,'MAXIMUM',mn(N,L,'SUBTRACT',dst.outputs['Value'],25.),0.);f=mn(N,L,'SUBTRACT',1.,mn(N,L,'EXPONENT',mn(N,L,'MULTIPLY',d,-.00010)));lp=N.new('ShaderNodeLightPath');g=mn(N,L,'MAXIMUM',lp.outputs['Is Camera Ray'],lp.outputs['Is Transmission Ray']);f=mn(N,L,'MULTIPLY',f,g);em=N.new('ShaderNodeEmission');em.inputs[0].default_value=(.0038,.0059,.010,1);mix=N.new('ShaderNodeMixShader');L.new(f,mix.inputs[0]);L.new(inp.outputs['Surface'],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Result'])
def air(m):
 n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');base=out.inputs['Surface'].links[0].from_socket;x=n.new('ShaderNodeGroup');x.node_tree=grp;l.new(base,x.inputs['Surface']);l.new(x.outputs['Result'],out.inputs['Surface']);return m

def mesh(name,V,F,M,mats,fast=False,roof_mask=None):
 V=np.asarray(V,'f4');F=np.asarray(F,'i4');xyz=np.stack([V[:,0],-V[:,2],V[:,1]],1).astype('f4')
 if roof_mask is not None:
  F=F.copy();F[~roof_mask]=F[~roof_mask][:,[0,2,1]];ii=np.flatnonzero(roof_mask);a=xyz[F[ii,1]]-xyz[F[ii,0]];b=xyz[F[ii,2]]-xyz[F[ii,0]];ix=ii[np.cross(a,b)[:,2]<0];F[ix]=F[ix][:,[0,2,1]]
 me=bpy.data.meshes.new(name)
 if fast:
  me.vertices.add(len(V));me.vertices.foreach_set('co',xyz.ravel());me.loops.add(F.size);me.loops.foreach_set('vertex_index',F.ravel());me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*3);me.polygons.foreach_set('loop_total',np.full(len(F),3,'i4'));me.update(calc_edges=False)
 else:me.from_pydata(xyz.tolist(),[],F.tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.asarray(M,'i4'));o=bpy.data.objects.new(name,me);s.collection.objects.link(o);return o

def inside_pad(P,poly,pad):
 # polygon ray-crossing + limited edge distance. Explicit footprint and
 # no blanket removal of unrelated neighboring highrises.
 poly=np.array(poly);lo=poly.min(0)-pad;hi=poly.max(0)+pad;sub=np.flatnonzero(((P>=lo)&(P<=hi)).all(1));out=np.zeros(len(P),bool)
 if not len(sub):return out
 q=P[sub];inside=np.zeros(len(q),bool);edge=np.ones(len(q),bool)*False
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  v=b-a;d0=q-a;n2=np.linalg.norm(v)**2
  if n2<1e-12:continue
  u=np.clip((d0*v).sum(1)/n2,0.,1.);edge|=np.linalg.norm(d0-u[:,None]*v,axis=1)<=pad
  den=b[1]-a[1];inside^=((a[1]>q[:,1])!=(b[1]>q[:,1]))&(q[:,0]<a[0]+(b[0]-a[0])*(q[:,1]-a[1])/(den if abs(den)>1e-12 else 1e-12))
 out[sub]=inside|edge;return out
# Load map-derived real geographic structure, extract only proxy faces
# identified by explicitly reconstructed named footprint masks.
B=np.load(E/'elevated-buildings-1510-mesh.npz');V=B['V'];F=B['F'];M=B['M'];pal=B['roofPaletteSRGB'];cent=V[F].mean(1);TP=json.load(open(J/'pearl-tower-physical-1536/pearl-tower-1536-public.json'));IF=json.load(open(J/'ifc-night-facades-1556/ifc-night-1556-public.json'));CC=json.load(open(J/'convention-center-physical-candidate/convention-center-public.json'));P=cent[:,[0,2]];rmasks={};rmasks['Pearl high map proxy near exact fitted shaft']= (np.linalg.norm(P-np.array(TP['axisXZ']),axis=1)<27)&(cent[:,1]>48)
for q in IF['towers']:rmasks['IFC '+q['mapWay']]=inside_pad(P,q['footprintXZ'],1.6)
rmasks['Convention Center mapped footprint']=inside_pad(P,CC['mapFootprintXZ'],1.4)
for g in CC['globes']:rmasks['Convention dome '+g['side']]=np.linalg.norm(P-np.asarray(g['centerXZ']),axis=1)<=g['mappedBaseRadiusM']+1.1
R=np.array(list(rmasks.values())).any(0);good=~R;idx=np.unique(F[good]);dic=np.full(len(V),-1,'i4');dic[idx]=np.arange(len(idx));F2=dic[F[good]];M2=M[good];V2=V[idx];drop={k:int(v.sum())for k,v in rmasks.items()};print('1644 proxy drop',drop,'buildings triangles',len(F2),flush=True)
# New night-only façade shader uses real geometry and window-scale cells.
# On/off occupancy varies in coherent floor/column groups and by district,
# not actual building occupants or measured illumination counts.
materials=[]
for i,c in enumerate(pal):
 m=basic('mapped city facade %02d'%i,(.009+.010*c[0],.010+.010*c[1],.013+.010*c[2]),.69);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);no=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Normal'],no.inputs[0]);dom=mn(n,l,'GREATER_THAN',mn(n,l,'ABSOLUTE',no.outputs['X']),mn(n,l,'ABSOLUTE',no.outputs['Y']))
 def band(v,pitch,lo,hi):
  x=mn(n,l,'FRACT',mn(n,l,'DIVIDE',v,pitch));return mn(n,l,'MULTIPLY',mn(n,l,'GREATER_THAN',x,lo),mn(n,l,'LESS_THAN',x,hi))
 x0=band(sep.outputs['X'],2.6,.13,.83);y0=band(sep.outputs['Y'],2.6,.13,.83);z0=band(sep.outputs['Z'],3.3,.20,.70);w0=mn(n,l,'MULTIPLY',mn(n,l,'ADD',mn(n,l,'MULTIPLY',y0,dom),mn(n,l,'MULTIPLY',x0,mn(n,l,'SUBTRACT',1.,dom))),z0)
 scaled=n.new('ShaderNodeVectorMath');scaled.operation='MULTIPLY';scaled.inputs[1].default_value=(1/2.6,1/2.6,1/3.3);l.new(geo.outputs['Position'],scaled.inputs[0]);fl=n.new('ShaderNodeVectorMath');fl.operation='FLOOR';l.new(scaled.outputs[0],fl.inputs[0]);wn=n.new('ShaderNodeTexWhiteNoise');l.new(fl.outputs[0],wn.inputs['Vector']);district=n.new('ShaderNodeTexNoise');district.inputs['Scale'].default_value=.017;district.inputs['Detail'].default_value=1.;l.new(geo.outputs['Position'],district.inputs[0]);th=mn(n,l,'ADD',.49,mn(n,l,'MULTIPLY',district.outputs['Fac'],.34));lit=mn(n,l,'GREATER_THAN',wn.outputs['Value'],th);st=mn(n,l,'MULTIPLY',mn(n,l,'MULTIPLY',lit,w0),mn(n,l,'ADD',.65,mn(n,l,'MULTIPLY',wn.outputs['Value'],2.0)));l.new(st,b.inputs['Emission Strength']);mx=n.new('ShaderNodeMixRGB');l.new(district.outputs['Fac'],mx.inputs[0]);mx.inputs[1].default_value=(*lin([.85,.55,.30]),1);mx.inputs[2].default_value=(*lin([.61,.74,.93]),1);l.new(mx.outputs[0],b.inputs['Emission Color']);materials.append(air(m))
for i,c in enumerate(pal):materials.append(air(basic('mapped roof dark %02d'%i,(.009,.011,.016),.79,0.,(.003,.004,.007),.35)))
bo=mesh('1644 actual mapped city broad night',V2,F2,M2,materials,True,M2>=10)
# Mapped river/road/land. Actual outlines retained. Physically reflective
# water and subtle aggregate road illumination (no asserted lampposts).
terrain=[air(basic('unobserved city land',(.012,.014,.016),.81)),basic('Huangpu physically reflective dark river',(.005,.009,.018),.13,.20,(.003,.004,.008),.5),air(basic('mapped vegetation areas night',(.008,.018,.009),.94)),basic('mapped road subdued warm area illumination',(.018,.018,.017),.82,0.,(.16,.073,.028),.09),air(basic('mapped path dark',(.019,.021,.023),.82))]
n=terrain[1].node_tree.nodes;l=terrain[1].node_tree.links;b=n.get('Principled BSDF');geo=n.new('ShaderNodeNewGeometry');noi=n.new('ShaderNodeTexNoise');noi.inputs['Scale'].default_value=1.7;noi.inputs['Detail'].default_value=3.;l.new(geo.outputs['Position'],noi.inputs['Vector']);bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.18;bu.inputs['Distance'].default_value=.055;l.new(noi.outputs['Fac'],bu.inputs['Height']);l.new(bu.outputs[0],b.inputs['Normal']);air(terrain[1]);air(terrain[3]);A=np.load(E/'elevated-terrain-1510-mesh.npz');to=mesh('1644 actual mapped land and river',A['V'],A['F'],A['M'],terrain,True,np.ones(len(A['F']),bool))
# Actual source-constrained 468m Oriental Pearl Tower geometry. Historical
# source shows blue light nodes and warmer lower shaft; estimate tint by
# material region and height rather than reproduce exact event program.
A=np.load(J/'pearl-tower-physical-1536/pearl-tower-1536-mesh.npz');pal2=[(.33,.31,.29),(.41,.43,.44),(.03,.03,.07),(.03,.04,.10),(.02,.04,.12),(.04,.07,.09),(.13,.15,.17),(.23,.25,.26),(.16,.17,.16),(.12,.03,.05),(.28,.32,.38),(.10,.15,.19),(.25,.25,.28),(.23,.025,.035),(.12,.12,.10),(.17,.04,.18),(.26,.16,.04),(.13,.13,.15)];emm={0:((.63,.014,.27),.85),1:((.04,.07,.16),.24),2:((.006,.033,.30),.25),3:((.007,.041,.45),.25),4:((.004,.027,.22),.20),6:((.016,.039,.17),.25),9:((.70,.015,.33),.9),10:((.20,.49,1.),3.0),12:((.64,.06,.31),.58),13:((.72,.015,.25),.95),15:((.62,.03,.53),.85),16:((.93,.55,.14),.95)};mm=[]
for i,c in enumerate(pal2):
 e,st=emm.get(i,((0,0,0),0));m=basic('Pearl region %d'%i,c,.48 if i in [0,8,14,17]else .24,.18,e,st)
 if i in [0,9]:
  n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],sep.inputs[0]);h=mn(n,l,'MINIMUM',1.,mn(n,l,'MAXIMUM',0.,mn(n,l,'DIVIDE',mn(n,l,'SUBTRACT',sep.outputs['Z'],115.),110.)));mx=n.new('ShaderNodeMixRGB');l.new(h,mx.inputs[0]);mx.inputs[1].default_value=(.95,.22,.062,1);mx.inputs[2].default_value=(.73,.008,.36,1);l.new(mx.outputs[0],b.inputs['Emission Color'])
 mm.append(air(m))
V=A['V'];F0=A['F'];FT=[];MT=[]
for f,m in zip(F0,A['M']):
 f=f[f>=0]
 for k in range(1,len(f)-1):FT.append([f[0],f[k],f[k+1]]);MT.append(m)
pearl=mesh('1644 source-constrained Pearl Tower',V,np.array(FT),np.array(MT),mm,True)
for poly in pearl.data.polygons:
 if poly.material_index in (0,1,2,3,4,12,13):poly.use_smooth=True
# Convention Center exact footprint and two physical globe structures.
A=np.load(J/'convention-center-physical-candidate/convention-center-mesh.npz');mm=[]
for i,q in enumerate(CC['materialNames']):
 color=np.array(q['rgb']);e=np.array(q.get('nightEmission',[0,0,0]),float);st=1.
 if i in [0,1]:e=color*.24 # approximate facade floodlight, roof separate
 elif i in [4,5,6,7]:e=np.array([.04,.18,.20])*(1.25 if i==6 else 1.) # teal internally illuminated sphere, not exact intensity
 elif i==8:e=np.array([.008,.01,.014])
 elif i==10:st=.7
 elif i==11:st=.95
 elif i==12:st=.76
 m=basic('Convention '+q['name'],color*.16,q['roughness'],q.get('metallic',0.),e,st);mm.append(air(m))
conv=mesh('1644 source-supported Convention Center',A['vertices'],A['triangles'],A['material_ids'],mm,True)
# IFC mapped twin envelopes with the exact prior supported night atlas
# alpha masks and measured horizontal-band heights. Unobserved areas
# get physical sparse window lighting, never a projected entire image.
BD=json.load(open(J/'ifc-luminous-bands-1557/ifc-bands-1557-public.json'))['towers'];countfaces=0
for q in IF['faces']:
 a0=np.array(q['startXZ']);b0=np.array(q['endXZ']);length=float(np.linalg.norm(b0-a0));ht=q['topY']-q['bottomY'];m=basic('IFC physical curtain + qualified color '+str(q['tower'])+':'+str(q['edgeIndex']),(.011,.022,.035),.30,.38);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');uv=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0]);vx=mn(n,l,'MULTIPLY',sep.outputs['X'],length);vy=mn(n,l,'MULTIPLY',sep.outputs['Y'],ht);sx=mn(n,l,'FRACT',mn(n,l,'DIVIDE',vx,1.42));sy=mn(n,l,'FRACT',mn(n,l,'DIVIDE',vy,4.65));w0=mn(n,l,'MULTIPLY',mn(n,l,'GREATER_THAN',sx,.14),mn(n,l,'GREATER_THAN',sy,.24));st=mn(n,l,'MULTIPLY',w0,.47);l.new(st,b.inputs['Emission Strength']);b.inputs['Emission Color'].default_value=(.45,.32,.17,1);tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(J/'ifc-night-facades-1556'/q['textureFile']));tex.extension='CLIP';l.new(uv.outputs['UV'],tex.inputs['Vector']);em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.66;mx=n.new('ShaderNodeMixShader');l.new(tex.outputs['Alpha'],mx.inputs[0]);l.new(b.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],n.get('Material Output').inputs[0]);air(m);V=np.array([[a0[0],q['bottomY'],a0[1]],[b0[0],q['bottomY'],b0[1]],[b0[0],q['topY'],b0[1]],[a0[0],q['topY'],a0[1]]]);me=bpy.data.meshes.new('IFC facade');me.from_pydata([tuple(world(v))for v in V],[],[(0,1,2,3)]);me.update();me.materials.append(m);uu=me.uv_layers.new(name='metric atlas');uu.data.foreach_set('uv',[0,0,1,0,1,1,0,1]);ob=bpy.data.objects.new('1644 IFC mapped facade',me);s.collection.objects.link(ob);countfaces+=1
VB=[];FB=[];MB=[]
def add(V,F,m):
 k=len(VB);VB.extend(V);FB.extend([[k+i for i in f]for f in F]);MB.extend([m]*len(F))
for i,q in enumerate(IF['towers']):
 po=np.array(q['footprintXZ']);y0=-3.43;H=q['knownHeightM'];c=po.mean(0);N=len(po);v=[[x,y0+H,z]for x,z in po]+[[*([c[0],y0+H,c[1]])]];add(v,[(N,j,(j+1)%N)for j in range(N)],1)
 for z in BD[i]['bands']:
  y=y0+z['heightAboveGradeM'];dx=po-c;dx/=np.linalg.norm(dx,axis=1,keepdims=True);po0=po+dx*.15;v=[[x,y-.12,z0]for x,z0 in po0]+[[x,y+.12,z0]for x,z0 in po0];ff=[]
  for j in range(N):k=(j+1)%N;ff.extend([[j,k,k+N],[j,k+N,j+N]])
  add(v,ff,0)
Bmat=air(basic('IFC warm horizontal lights',(.3,.19,.07),.35,.1,(1.,.65,.28),1.9));Rmat=air(basic('IFC dark roof',(.012,.016,.022),.65));mesh('1644 IFC actual inferred light-band placement',np.array(VB),np.array(FB),np.array(MB),[Bmat,Rmat],True)
# Independently measured People's Heroes memorial tapered pylons. Historic
# photo shows red uplighting; use explicit historical visual cue only.
M0=json.load(open(p/'north-context-1016/memorial-1078/geometry-1078-private.json'));mp=air(basic('historic memorial red uplight candidate',(.22,.025,.03),.76,0.,(.77,.012,.035),.95));
for vv in M0['pylonVertices']:
 ff=[]
 for f in M0['faces']:
  for k in range(1,len(f)-1):ff.append([f[0],f[k],f[k+1]])
 mesh('1644 actual source fitted memorial',np.array(vv),np.array(ff),np.zeros(len(ff),'i4'),[mp])
# Actual fixed 50mm archived camera fitted independently, no overlaid photo.
camd=bpy.data.cameras.new('1644 50mm archive candidate');cam=bpy.data.objects.new(camd.name,camd);s.collection.objects.link(cam);s.camera=cam;cam.location=world(C['cameraWorldXYZ']);cam.rotation_euler=Matrix(C['blenderCameraRotationMatrix']).to_euler();camd.sensor_width=36.;camd.sensor_fit='HORIZONTAL';camd.lens=50.;camd.clip_end=20000.;camd.clip_start=.10
s.world=bpy.data.worlds.new('1644 dark approximate night sky');s.world.use_nodes=True;bg=s.world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.016,.024,.044,1);bg.inputs[1].default_value=.18
s.view_settings.view_transform='Standard';s.view_settings.exposure=0.;s.view_settings.gamma=1.;s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.adaptive_threshold=.045;s.cycles.max_bounces=6;s.cycles.diffuse_bounces=2;s.cycles.glossy_bounces=4;s.cycles.use_denoising=False;s.render.resolution_x=1080;s.render.resolution_y=720;s.render.resolution_percentage=100;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.render.use_persistent_data=False
rep={'onlyStandalonePhysicalMappedScene':True,'camera':C,'mappedBuildingTriangles':len(F2),'mappedLandTriangles':len(A['F'])if 'F'in A.files else len(to.data.polygons),'scopedNamedProxyFacesRemoved':drop,'PearlTriangles':len(FT),'ConventionTriangles':len(conv.data.polygons),'IFCactualFacadeCount':countfaces,'IFCphysicalBandTriangles':len(FB),'sourceRelativeTargetStatistics':cal['regionStatistics'],'limits':'Fixed archival camera, independent geometry holdouts; 2019 lighting reference and modern mapped/estimated geometry, not exact historic reconstruction/weather/current light program. Sparse physically shaded lights, no full image projection, no near cabin/interior or real route claim.'};(O/'compact-night-public.json').write_text(json.dumps(rep,indent=2));print('1644 compact city ready',len(F2),len(FT),len(conv.data.polygons),flush=True);s.render.filepath=str(O/'archive-night-50mm.png');t=time.time();bpy.ops.render.render(write_still=True);rep['actualRender']=True;rep['seconds']=time.time()-t;(O/'compact-night-public.json').write_text(json.dumps(rep,indent=2))
