"""Add bounded physical lower podium relief and supported photo detail to existing Bright tower.
No whole-building replacement; preserve previously reconstructed tower/roof and upper wall textures.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-guangming-1768';A=J/'signal-guangming-podium-1772';O=J/'signal-guangming-podium-render-1772';O.mkdir(exist_ok=True)
a=json.load(open(D/'guangming-context-public.json'));cams={v['row']:v for v in a['views']};atlas=json.load(open(A/'podium-atlas-public.json'));P=np.array(a['actual_polygon_xz'])
s=bpy.context.scene;c=s.camera;old=bpy.data.objects.get('1651 Bright source-consistent physical crown');assert old and old.type=='MESH' and len(old.data.polygons)==41822
res=[62,69];crop=[340,540,760,930]
# Source observed podium masks: rows62 and69 wholly withheld from the atlas or height fit.
polys={62:[(410,645),(489,642),(548,657),(548,812),(522,883),(413,885),(407,775)],69:[(425,638),(510,635),(595,665),(603,715),(560,742),(515,712),(435,685)]}
rep={'limits':'Only existing mapped podium structure is detailed, physically modeled tall glass bays, stone pilasters and bands from multiple native training photos. Upper tower/roof unchanged; optional fixed training photo texture where supported. Actual local reserves 62/69. No claim of surveyed exact openings.','cropXYXY':crop,'localReserves':res,'reservePolygons':polys,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(label):
 s.render.filepath=str(O/(label+'.png'));tt=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-tt});(O/'podium-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:look(i);render(str(i)+'-baseline')
V=[];F=[];M=[]
def v3(xz,y):return np.array([xz[0],y,xz[1]])
def box(o,du,dv,dz,mat):
 o,du,dv,dz=map(np.asarray,(o,du,dv,dz));vv=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);ce=vv.mean(0);off=len(V);V.extend(vv.tolist())
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:
  for tr in [(q[0],q[1],q[2]),(q[0],q[2],q[3])]:
   z=vv[list(tr)];tr=tr if np.cross(z[1]-z[0],z[2]-z[0])@(z.mean(0)-ce)>0 else(tr[0],tr[2],tr[1]);F.append([off+i for i in tr]);M.append(mat)
sign=np.sign(np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1)))
# Two observed exposed facades, bounded panels rather than all unobserved rear walls.
for i,j,lim in [(1,2,1.0),(2,3,.48)]:
 a0,b0=P[i],P[j];e=b0-a0;L0=np.linalg.norm(e);e/=L0;n=np.array([e[1],-e[0]])*sign;L=L0*lim
 def strip(x,y,l,h,dep,mi,off=.02):box(v3(a0+e*x+n*off,y),v3(e*l,0),v3(n*dep,0),[0,h,0],mi)
 # Existing neutral mass runs from ground to approx 25m. Visible glass bands from native source around 10–20m.
 for y,h,depth in [(24.0,.62,.63),(23.25,.34,.35),(21.0,.42,.33),(9.65,.48,.42),(8.8,.37,.3),(0.0,.35,.25),(-4.2,.45,.25)]:
  strip(0,y,L,h,depth,1)
 bay=L/max(3,round(L/5.3));count=int(round(L/bay))
 for k in range(count):
  x=k*bay;xx=x+bay*.19;width=bay*.64
  # Deep dark glazing panels bounded by stone piers, actual photos show 2–3 tall columns per face.
  strip(xx,10.2,width,10.0,.09,2,.10)
  strip(xx-.12,10.1,width+.24,.18,.22,1,.11);strip(xx-.12,20.15,width+.24,.19,.22,1,.11)
  for yy in [12.3,14.6,16.9,19.2]:strip(xx,yy,width,.10,.14,3,.14)
  for z in [.34,.68]:strip(xx+width*z,10.2,.105,10.,.13,3,.13)
  # Smaller lower arch-like windows: rectangular dark glass with rounded top, no false doorway functionality.
  xz=a0+e*(xx+width/2)+n*.12;radius=width*.43;bottom=0.1;spring=5.9;poly=[v3(xz-e*radius,bottom),v3(xz+e*radius,bottom),v3(xz+e*radius,spring)]
  for angle in np.linspace(0,np.pi,13)[1:]:poly.append(v3(xz+e*(np.cos(angle)*radius),spring+np.sin(angle)*radius))
  off=len(V);V.extend([v.tolist()for v in poly])
  for j2 in range(1,len(poly)-1):F.append([off,off+j2,off+j2+1]);M.append(2)
  for yy in np.arange(1.5,6.0,1.4):strip(xx,yy,width,.08,.05,3,.15)
  # limestone pier on either side
  strip(x,9.2,.48,12.5,.24,0,.08)
  strip(x,0,.45,8.6,.22,0,.08)
  for y in np.arange(-1,9,1.4):strip(x,y,min(bay,L-x),.065,.045,4,.09)
 strip(max(0,L-.45),9.2,.45,12.5,.24,0,.08)
 # small horizontal windows between dark upper glazing and main shaft.
 for k in range(count):
  x=k*bay+bay*.35;strip(x,21.75,bay*.30,1.20,.075,2,.10)
def mat(name,rgb,rough,metal=0):
 m=bpy.data.materials.new('1772 Guangming '+name);m.use_nodes=True;nd=m.node_tree.nodes;b=next(n for n in nd if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
mats=[mat('pale stone panels',[.46,.40,.33],.72),mat('cornice carved trim',[.55,.48,.40],.70),mat('deep cool green glass',[.055,.085,.076],.31,.18),mat('bronze dark mullion',[.08,.071,.061],.45,.38),mat('stone joint',[.24,.22,.20],.70)]
me=bpy.data.meshes.new('1772 Guangming physical visible podium relief');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for q,mi in zip(me.polygons,M):q.material_index=mi
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['physicalTriangles']=len(F)
for i in res:look(i);render(str(i)+'-physical')
for item in atlas['walls']:
 if item['supportedTexels']<250:continue
 q=np.asarray(item['quadXYZ']);e=q[1]-q[0];nn=np.array([e[2],0.,-e[0]]);nn/=np.linalg.norm(nn)
 # Put the sparse photo texture just outside synthetic glass, but behind projecting trim.
 mid=q.mean(0);vec=mid-np.array([P.mean(0)[0],mid[1],P.mean(0)[1]]);nn=nn if nn@vec>0 else -nn;q+=nn*.015
 mesh=bpy.data.meshes.new('1772 native podium wall '+str(item['edge']));mesh.from_pydata([tuple(w(x))for x in q],[],[(0,1,2,3)]);mesh.update();uv=mesh.uv_layers.new(name='fixed photo UV');uv.data.foreach_set('uv',np.array([(0,0),(1,0),(1,1),(0,1)],np.float32).ravel())
 m=bpy.data.materials.new(mesh.name);m.use_nodes=True;nd=m.node_tree.nodes;nd.clear();lk=m.node_tree.links;tex=nd.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(A/item['texturePrivateFile']));tex.image.pack();tex.interpolation='Linear';tex.extension='CLIP';tr=nd.new('ShaderNodeBsdfTransparent');em=nd.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;lk.new(tex.outputs['Color'],em.inputs['Color']);mix=nd.new('ShaderNodeMixShader');lk.new(tex.outputs['Alpha'],mix.inputs[0]);lk.new(tr.outputs[0],mix.inputs[1]);lk.new(em.outputs[0],mix.inputs[2]);out=nd.new('ShaderNodeOutputMaterial');lk.new(mix.outputs[0],out.inputs['Surface']);m.cycles.emission_sampling='NONE';mesh.materials.append(m)
 ob=bpy.data.objects.new(mesh.name,mesh);s.collection.objects.link(ob);ob.visible_shadow=False;ob.visible_diffuse=False;ob.visible_glossy=False
rep['atlasSupportedTexels']=sum(x['supportedTexels']for x in atlas['walls'])
for i in res:look(i);render(str(i)+'-atlas')
look(73,False);s.render.resolution_x=900;s.render.resolution_y=818;render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-guangming-podium-1772.blend'))
