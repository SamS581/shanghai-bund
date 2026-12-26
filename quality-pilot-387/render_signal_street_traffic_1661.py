"""Actual compact west-shore street context with mapped carriageway
geometry, explicitly inferred lane markings and simulated CC0 traffic.
Actual road support is ray-checked at each mark/vehicle footprint.
Sky is trained only on sky observations, not a source-image billboard."""
import bpy,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'signal-street-sky-candidate-1660';O=J/'signal-street-traffic-actual-1661';O.mkdir(exist_ok=True);s=bpy.context.scene
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
def m0(name,rgb,roughness=.8,metallic=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=roughness;b.inputs['Metallic'].default_value=metallic;return m
def mesh(name,V,F,M,mats):
 me=bpy.data.meshes.new(name);me.from_pydata([tuple(world(v))for v in V],[],F);me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.array(M,'i4'));o=bpy.data.objects.new(name,me);s.collection.objects.link(o);return o
# Reuse calibrated environment-coordinate mapping and separate camera/
# ambient/glossy backgrounds from previously tested physical scene.
lib=str(p/'quality-pilot-959-composed-WIP.blend')
with bpy.data.libraries.load(lib,link=False)as (a,b):b.worlds=[a.worlds[0]];b.collections=[n for n in a.collections if n.startswith('730 simulated ')]
assert len(b.collections)>=10;cols={c.name:c for c in b.collections if c};s.world=b.worlds[0];n=s.world.node_tree.nodes;env=next(a for a in n if a.type=='TEX_ENVIRONMENT');env.image=bpy.data.images.load(str(D/'near-dusk-sky-candidate-private.png'));n['Camera sky radiance'].inputs['Strength'].default_value=1.;n['World illumination'].inputs['Strength'].default_value=1.40;n['Glossy physical sky'].inputs['Strength'].default_value=1.0
# Source-backed diffuse scene, modest directional sunlight only (dusk).
for ob in s.objects:
 if ob.type=='LIGHT' and ob.data.type=='SUN':ob.data.energy=.15;ob.data.angle=.4
# Existing licensed CC0 asphalt texture: use metric planar UV on the
# actual mapped road triangles, physically scaled normal/roughness.
terr=bpy.data.objects['1656 continuous graded mapped terrain'];mat=next(m for m in terr.data.materials if m.name.startswith('1651 mapped carriageway'));uv=terr.data.uv_layers.new(name='1661 metric street UV');uv.data.foreach_set('uv',np.array([(terr.data.vertices[loop.vertex_index].co.x/3.,terr.data.vertices[loop.vertex_index].co.y/3.)for loop in terr.data.loops],'f4').ravel());n=mat.node_tree.nodes;l=mat.node_tree.links;bs=n.get('Principled BSDF');uvn=n.new('ShaderNodeUVMap');uvn.uv_map=uv.name
E=J/'external-day-assets-1629'
def tex(f,cs):
 t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(E/f),check_existing=True);t.image.colorspace_settings.name=cs;t.extension='REPEAT';l.new(uvn.outputs[0],t.inputs['Vector']);return t
al=tex('clean_asphalt_Diffuse_2k.jpg','sRGB');rough=tex('clean_asphalt_Rough_2k.jpg','Non-Color');normal=tex('clean_asphalt_nor_gl_2k.jpg','Non-Color');l.new(al.outputs[0],bs.inputs['Base Color']);l.new(rough.outputs[0],bs.inputs['Roughness']);nm=n.new('ShaderNodeNormalMap');nm.uv_map=uv.name;nm.inputs['Strength'].default_value=.65;l.new(normal.outputs[0],nm.inputs['Color']);l.new(nm.outputs[0],bs.inputs['Normal'])
# Actual marked road support: reject geometry that lands on public
# walkway, ground outside mapped carriageway, or unknown surfaces.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();roadmatIndex=terr.data.materials.find(mat.name)
def support(q,isroad=True):
 hit,pt,no,fi,ob,_=s.ray_cast(dg,Vector((float(q[0]),-float(q[1]),5.0)),Vector((0,0,-1)),distance=25)
 if not hit or ob!=terr:return None
 mi=ob.data.polygons[fi].material_index
 if isroad and mi!=roadmatIndex:return None
 if not isroad and mi==roadmatIndex:return None
 return float(pt.z)
def path_sample(P,l):
 ds=np.linalg.norm(np.diff(P,axis=0),axis=1);cum=np.r_[0,np.cumsum(ds)];i=int(np.clip(np.searchsorted(cum,l)-1,0,len(ds)-1));u=(P[i+1]-P[i])/max(ds[i],1e-8);q=P[i]+np.clip(l-cum[i],0,ds[i])*u;v=np.array([-u[1],u[0]]);return q,u,v,float(cum[-1])
def scope(q):return 65<q[0]<280 and 445<q[1]<655
white=m0('1661 physically worn white road marking',(.67,.68,.64),.79);yellow=m0('1661 warm road center edge',(.65,.51,.22),.82);VP=[];FP=[];MP=[]
def add_quad(q0,q1,off,w,mi):
 q,u,v,_=q0;r,uu,vv,_=q1;a=q+(off-w/2)*v;b=q+(off+w/2)*v;c=r+(off+w/2)*vv;d=r+(off-w/2)*vv;P=[a,b,c,d];hits=[support(x)for x in P]
 if any(y is None for y in hits):return False
 i=len(VP);VP.extend([[x[0],h+.012,x[1]]for x,h in zip(P,hits)]);FP.extend([[i,i+1,i+2],[i,i+2,i+3]]);MP.extend([mi,mi]);return True
roads=json.load(open(D/'street-lane-map-public.json'))['roads'];roadrows=[];markTry=0;markOK=0;laneW=3.25
for r in roads:
 P=np.array(r['actualMappedCenterlineXZ']);_,_,_,L=path_sample(P,0.);ok=0;tr=0
 for a in np.arange(0,L,1.0):
  q=path_sample(P,a);b=path_sample(P,min(L,a+1.0))
  if not scope(q[0]):continue
  for o in [-1.625,1.625]:
   if int(a)%8<3:tr+=1;ok+=add_quad(q,b,o,.13,0)
  for o in [-4.875,4.875]:
   tr+=1;ok+=add_quad(q,b,o,.14,0)
 markTry+=tr;markOK+=ok;roadrows.append({'osmWay':r['osmWay'],'inScopeMarkSegmentsAttempted':tr,'supportedMarkSegments':ok})
marks=mesh('1661 source-map lane edges and dashed paint',VP,FP,MP,[white,yellow])
# Licensed CC0 vehicle collections instanced without cloning mesh
# storage; forward along mapped one-way directions. Anonymous traffic
# distribution follows observed busy street qualitatively, not identity.
rng=np.random.default_rng(1661);placements=[];reject={'support':0,'overlap':0};sizes={'family-sedan':(4.91,2.10),'suv':(4.66,2.14),'city-bus':(12.4,2.89),'double-deck':(12.4,2.89)}
# Exact oriented bounding rectangles, reject overlap on curved/meeting
# lanes. Conservative margins avoid touching other assets.
def obb_overlap(c,u,v,L,W,q):
 c0=np.array(q['centerXZ']);u0=np.array(q['directionXZ']);v0=np.array([-u0[1],u0[0]])
 for a in [u,v,u0,v0]:
  sep=abs(np.dot(c-c0,a));r0=(L/2+.5)*abs(np.dot(u,a))+(W/2+.11)*abs(np.dot(v,a));r1=(q['lengthM']/2+.5)*abs(np.dot(u0,a))+(q['widthM']/2+.11)*abs(np.dot(v0,a))
  if sep>=r0+r1:return False
 return True
def spawn(P,d,off,kind,paint):
 q,u,v,_=path_sample(P,d);c=q+off*v;L,W=sizes[kind]
 if not scope(c):return False
 sample=[c]+[c+du*u+dv*v for du in [-L*.43,0,L*.43]for dv in [-W*.46,W*.46]]
 ys=[support(x)for x in sample]
 if any(h is None for h in ys)or max(ys)-min(ys)>.42:reject['support']+=1;return False
 if any(obb_overlap(c,u,v,L,W,z)for z in placements):reject['overlap']+=1;return False
 col=cols[f'730 simulated {kind} {paint}'];o=bpy.data.objects.new(f'1661 anonymous {kind} {len(placements):02}',None);o.instance_type='COLLECTION';o.instance_collection=col;s.collection.objects.link(o);o.location=world([c[0],float(ys[0])+.02,c[1]]);o.rotation_euler.z=math.atan2(u[0],u[1]);# local forward -Y
 placements.append({'kind':kind,'template':col.name,'centerXZ':c.tolist(),'directionXZ':u.tolist(),'lengthM':L,'widthM':W,'supportRangeM':float(max(ys)-min(ys)),'supportSamples':len(ys)});return True
for road in roads:
 P=np.array(road['actualMappedCenterlineXZ']);_,_,_,L=path_sample(P,0.)
 for lane in [-laneW,0.,laneW]:
  d=4.+float(rng.uniform(0,7))
  while d<L-7:
   q0=path_sample(P,d)
   if scope(q0[0]):
    kind=('city-bus' if rng.random()<.22 else 'family-sedan')if abs(lane)>3 else ('suv' if rng.random()<.26 else 'family-sedan')
    paint=int(rng.integers(0,2 if kind=='city-bus' else 3 if kind=='suv' else 4));ok=spawn(P,d,lane,kind,paint)
    d+=sizes[kind][0]+float(rng.uniform(4.0,10.0))if ok else 4.
   else:d+=8.
# Actual inferred street lamps: shoulder ray supported off carriageway.
iron=m0('1661 street lamp dark powder-coated steel',(.055,.063,.062),.47,.65);glass=m0('1661 warm luminaire diffuser',(.85,.68,.38),.4);bs0=glass.node_tree.nodes.get('Principled BSDF');bs0.inputs['Emission Color'].default_value=(1.,.70,.36,1);bs0.inputs['Emission Strength'].default_value=2.7
VP=[];FP=[];MP=[];lamps=[]
def add(v,f,m):
 i=len(VP);VP.extend(v);FP.extend([[i+j for j in q]for q in f]);MP.extend([m]*len(f))
def tube(a,b,r,m,N=10):
 a=np.array(a);b=np.array(b);d=b-a;LL=np.linalg.norm(d)
 if LL<1e-6:return
 d/=LL;u=np.cross(d,[0,1,0])
 if np.linalg.norm(u)<.001:u=np.cross(d,[1,0,0])
 u/=np.linalg.norm(u);v=np.cross(d,u);Q=[]
 for c in (a,b):Q.extend([c+r*(np.cos(k*2*np.pi/N)*u+np.sin(k*2*np.pi/N)*v)for k in range(N)])
 ff=[]
 for k in range(N):j=(k+1)%N;ff.extend([(k,j,j+N),(k,j+N,k+N)])
 add(Q,ff,m)
for road in roads:
 P=np.array(road['actualMappedCenterlineXZ']);_,_,_,L=path_sample(P,0.)
 for d in np.arange(10,L,23.):
  c,u,v,_=path_sample(P,d)
  if not scope(c):continue
  for side in [-1,1]:
   q=c+side*v*6.;y=support(q,isroad=False)
   if y is None or any(np.linalg.norm(q-np.array(r))<10 for r in lamps):continue
   # No lights on the lower public seat zone if its exact source surface
   # overrides backing: support() rejects that. Roadside mounts inferred.
   lamps.append(q.tolist());base=np.array([q[0],y,q[1]]);top=base+[0,6.6,0];arm=top+np.array([-side*v[0]*1.3,.13,-side*v[1]*1.3]);tube(base,top,.065,0);tube(top,arm,.038,0);tube(arm-[0,.05,0],arm+[0,.07,0],.18,1)
   ld=bpy.data.lights.new('1661 warm city street pool','POINT');ld.energy=95.;ld.color=(1.,.72,.38);ld.shadow_soft_size=.35;o=bpy.data.objects.new(ld.name,ld);s.collection.objects.link(o);o.location=world(arm-[0,.12,0])
lampsOb=mesh('1661 physically inferred local streetlight fixtures',VP,FP,MP,[iron,glass])if FP else None
# Camera-matched and translated actual physical render suite.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];g=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');vv=g['V'].reshape(len(g['stations']),len(g['lateral']),3);st=g['stations'];qq=np.array([np.interp(245,st,vv[:,16,k])for k in range(3)]);qq[1]+=.035
cases={'source65-street':(C[65],np.array([191.,-5.5,546.8]),850),'source62-street':(C[62],np.array([191.5,-4.1,518.]),720),'upper-eye-245':(qq+[0,1.65,0],qq+[-20,-1.,6],750)}
rep={'mappedThreeLaneRoads':len(roads),'markingsSupported':markOK,'markingsAttempted':markTry,'roadRows':roadrows,'anonymousVehicles':len(placements),'vehicleSupportSamples':sum(x['supportSamples']for x in placements),'rejectedVehicles':reject,'maxVehicleSupportHeightSpreadM':max((x['supportRangeM']for x in placements),default=None),'inferredStreetLights':len(lamps),'skyTrainingReport':json.load(open(D/'near-dusk-sky-public.json')),'sourceLicenses':json.load(open(p/'street-vehicles-726/vehicle-template-730-public.json'))['sources'],'limits':'Actual mapped street centerlines and three-lane OSM tags, paint widths and occupancy inferred, licensed CC0 vehicles simulated; support and collision checked, no exact vehicle traffic or road survey. Dusk sky fit is sky-only measured appearance with inferred fill. Near buildings, foliage and crowds remain incomplete.','views':[]}
(O/'street-traffic-public.json').write_text(json.dumps(rep,indent=2));(O/'street-traffic-placements-private.json').write_text(json.dumps(placements,indent=2))
cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';s.render.resolution_x=1080;s.render.resolution_y=720;s.cycles.samples=18;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.render.use_persistent_data=False;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.view_settings.view_transform='Standard'
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases)
for k in keys:
 c,t,F=cases[k];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/1080;s.render.filepath=str(O/(k+'.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'id':k,'seconds':time.time()-st});(O/'street-traffic-public.json').write_text(json.dumps(rep,indent=2))
# All selected collections are shared and packed; no giant original world imported.
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-street-1661.blend'))
