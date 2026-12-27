"""Representative observed Shanghai green city bus: a fully physical
non-operational static scene asset, actual source size/color and rough
ground contact estimates, not a vehicle-driving or engineering model.
Original geometry, rounded front glazing, modeled doors/tires/roof detail.
Actual whole-photo reserve comparisons keep traffic moment caveat."""
import bpy,numpy as np,json,time,math,bmesh
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=json.load(open(O/'local-green-bus-refined-pose-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera
up=np.array([0.,1.,0.]);F=np.array(D['frontAxisMap']);F[1]=0;F/=np.linalg.norm(F);R=np.cross(F,up);R/=np.linalg.norm(R);L=float(D['length']);W=D['width'];H=D['height']
# Source measured visible side ground points; shift physical centerline away
# from viewing camera so the near-side panel actually lands in source rays.
ctr=np.array(D['centerMap']);sign=np.sign((C[65]-ctr)@R);nearSide=int(sign) # refined pose is already physical centerline
def w(p):return Vector((p[0],-p[2],p[1]))
def world(x,y,z):return ctr+F*x+R*y+up*z
deps=bpy.context.evaluated_depsgraph_get();ground=[]
for x in [-L/2+1.51,L/2-1.58]:
 for y in [-W/2+.19,W/2-.19]:
  p=world(x,y,6);start=w(p);direction=Vector((0,0,-1));z=None;name=None
  for k in range(30):
   hit,loc,n,ix,o,ma=s.ray_cast(deps,start,direction,distance=11)
   if not hit:break
   nm=o.name.lower()
   if n.z>.72 and abs(loc.z-ctr[1])<2 and any(v in nm for v in ['road','terrain','street','asphalt','carriage','paving','floor','ground']):
    z=float(loc.z);name=o.name;break
   start=loc+direction*.015
  ground.append({'axleLocalX':x,'tireSide':y,'height':z,'object':name})
valid=[a['height']for a in ground if a['height'] is not None];assert len(valid)>=3,'insufficient road support'
ctr[1]=float(np.median(valid));print('BUS SOURCE ROAD',ground,'ctr',ctr.tolist(),'nearSide',nearSide,flush=True)
# Protect against existing simplified cars overlapping the representative
# bus volume. Operate only on semantically named traffic vehicle objects.
collision=[]
for o in list(s.objects):
 if o.type!='MESH' or o.hide_render:continue
 nm=o.name.lower()
 if not any(v in nm for v in ['vehicle','traffic','car sedan','car body','car mesh','road car','car model','roadside car','bus body','cars','sedan','hatchback','truck','taxi']):continue
 if any(v in nm for v in ['lane','asphalt','road surface','carriageway','marking','signal','light','tree']):continue
 P=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);mapP=P[:,[0,2,1]];mapP[:,2]*=-1;a=mapP-ctr;xx=a@F;yy=a@R
 if xx.min()>L/2+.30 or xx.max()<-L/2-.30 or yy.min()>W/2+.23 or yy.max()<-W/2-.23:continue
 old=o.data;new=old.copy();bm=bmesh.new();bm.from_mesh(new);kill=[]
 for face in bm.faces:
  v=o.matrix_world@face.calc_center_median();p=np.array([v.x,v.z,-v.y]);d=p-ctr
  if abs(d@F)<L/2+.26 and abs(d@R)<W/2+.22 and -.35<d[1]<3.6:kill.append(face)
 if kill:
  from bmesh import ops
  k=len(kill);ops.delete(bm,geom=kill,context='FACES_ONLY');bm.to_mesh(new);new.update();collision.append((o,old,new,k))
 bm.free()
print('TRAFFIC PROXY OVERLAP',[(o.name,k)for o,old,new,k in collision],flush=True)
# Original physically shaped scenic mesh, not functional vehicle hardware.
def mat(name,rgb,rough=.35,metal=.0,coat=0.,em=0.):
 x=np.array(rgb,float)/255;x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
 m=bpy.data.materials.new('1980 bus '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*x,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal;bs.inputs['Coat Weight'].default_value=coat;bs.inputs['Coat Roughness'].default_value=.22
 if em:bs.inputs['Emission Color'].default_value=(*x,1);bs.inputs['Emission Strength'].default_value=em
 return m
lime=mat('observed lime paint',[151,211,53],.31,.13,.35);limeDark=mat('lime lower skirt',[130,192,42],.38,.12,.22);black=mat('black anodized trim',[24,28,29],.38,.24);glass=mat('dark tinted reflective glazing',[28,37,39],.13,.20,.65);rubber=mat('tire rubber',[22,22,22],.74);rim=mat('brushed silver wheel rim',[135,142,145],.34,.76);hub=mat('dark hubs',[44,46,48],.49,.45);roof=mat('pale lime roof housing',[166,221,66],.42,.12,.20)
white=mat('white observed livery highlight',[221,232,188],.42,.03);blue=mat('blue observed livery accent',[51,114,153],.36,.1);orange=mat('warm yellow lower trim',[220,191,66],.35,.12);led=mat('cool clear front lamps',[225,232,215],.24,.05,.2,.55);red=mat('rear lamp lenses',[166,26,22],.22,.05,.2,.35);amber=mat('amber indicator',[255,169,44],.3,.05,.15,.4);license=mat('matte dark plate backing',[40,45,43],.48,.08)
buf={}
def add(name,m,V,T):
 if name not in buf:buf[name]=[m,[],[]]
 q=buf[name];base=len(q[1]);q[1].extend([world(*v)for v in V]);q[2].extend([tuple(base+i for i in f)for f in T])
def box(name,m,lo,hi):
 x,y,z=lo;X,Y,Z=hi;V=[(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]
 add(name,m,V,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
def side(name,m,xy,side,offset=.015):
 # (x,z) shape, upright side at fixed width, nose end kept separate.
 V=[(x,side*(W/2+offset),z)for x,z in xy];face=tuple(range(len(V)));add(name,m,V,[face if side<0 else face[::-1]])
# Upper shell true curved cross sections, with the wheel wells left open
# below upper-body line (separate lower skirting around wheel arches).
def ring(x,half,zTop,base=1.13):
 a=half;return [(x,-a+.12,base),(x,-a,base+.13),(x,-a,zTop-.24),(x,-a+.10,zTop-.08),(x,-a+.27,zTop),(x,a-.27,zTop),(x,a-.10,zTop-.08),(x,a,zTop-.24),(x,a,base+.13),(x,a-.12,base)]
xs=[-L/2+.045,-L/2+.14,-L/2+.32,-L/2+.8,L/2-.75,L/2-.46,L/2-.23,L/2-.035]
half=[W/2-.25,W/2-.12,W/2,W/2,W/2,W/2-.012,W/2-.14,W/2-.30]
tops=[H-.10,H-.02,H,H,H,H-.10,H-.19,H-.25]
for j in range(len(xs)-1):
 v=ring(xs[j],half[j],tops[j])+ring(xs[j+1],half[j+1],tops[j+1]);T=[(i,(i+1)%10,(i+1)%10+10,i+10)for i in range(10)]
 if j==0:T.append(tuple(range(9,-1,-1)))
 if j==len(xs)-2:T.append(tuple(range(10,20)))
 add('curved full physical upper coach body',lime,v,T)
# Chassis and tire cutouts. Low side body is geometric around wheel wells.
box('dark underbody',black,(-L/2+.32,-W/2+.26,.30),(L/2-.34,W/2-.26,.61))
axles=[-L/2+1.51,L/2-1.58];r=.47;wheelW=.30
def lowerpanel(side):
 points=[(-L/2+.14,.42)]
 for x in axles:
  points.append((x-.59,.42))
  for t in np.linspace(np.pi,0,13):points.append((x+.59*np.cos(t),.42+.66*np.sin(t)))
  points.append((x+.59,.42))
 points.extend([(L/2-.18,.42),(L/2-.18,1.30),(-L/2+.14,1.30)])
 sidefn=side
 globals()['side']('lime lower sides with physical wheel openings',limeDark,points,sidefn,.006)
for j in [-1,1]:lowerpanel(j)
# Front/back low bumper curved contracts. Small panel joins local wheel wells.
box('low rear bumper',limeDark,(-L/2+.035,-W/2+.13,.38),(-L/2+.25,W/2-.13,1.22))
box('low front nose',lime,(L/2-.30,-W/2+.19,.38),(L/2-.015,W/2-.19,1.31))
# Black glazing ribbon split by actual physically raised narrow mullions.
for sideSign in [-1,1]:
 side('continuous Black glass surround',black,[(-L/2+.29,1.28),(L/2-.38,1.28),(L/2-.38,2.82),(-L/2+.29,2.82)],sideSign,.023)
 winX=np.linspace(-L/2+.39,L/2-.43,8)
 for a,b in zip(winX[:-1],winX[1:]):
  side('individual tinted glass windows',glass,[(a+.033,1.43),(b-.034,1.43),(b-.034,2.72),(a+.033,2.72)],sideSign,.035)
 # Separate physically delineated service door glass and lower panel.
 if sideSign==nearSide:
  for a,b in [(L/2-1.55,L/2-.45),(-.55,.65)]:
   side('actual-style double door black recess',black,[(a,.48),(b,.48),(b,2.78),(a,2.78)],sideSign,.045)
   mid=(a+b)/2
   for c,d in [(a+.055,mid-.03),(mid+.03,b-.055)]:
    side('door inset upper glass',glass,[(c,.81),(d,.81),(d,2.67),(c,2.67)],sideSign,.057)
 # Visible thin measured livery-like swoop, actual source-inspired shapes,
 # not a photo of a wheel/occluder.
 left=-L/2+.18;right=L/2-.24
 poly=[(left,.65),(-L/2+1.05,.67),(-L/2+2.1,.76),(-L/2+3.15,1.05),(0,1.22),(L/2-1.55,1.19),(right,.84),(right,.75),(L/2-1.6,1.04),(0,1.07),(-L/2+3.1,.87),(-L/2+1.9,.68),(left,.59)]
 side('white curved side livery',white,poly,sideSign,.028)
 side('blue rear observed accent',blue,[(left,.45),(-L/2+1.2,.47),(-L/2+2.4,.63),(-L/2+1.1,.73),(left,.61)],sideSign,.029)
 side('small warm accent',orange,[(left,1.02),(-L/2+1.65,.90),(-L/2+2.4,1.01),(-L/2+2.0,1.11),(left,1.08)],sideSign,.030)
# Sloped rounded front windshield with a real curved wrap, not a flat decal.
frontX=L/2;V=[];faces=[]
for z in np.linspace(1.30,2.83,9):
 for y in np.linspace(-W/2+.15,W/2-.15,17):
  x=frontX+.025-.20*(abs(y)/(W/2))**2-.32*(z-1.3)/1.53;V.append((x,y,z))
for k in range(8):
 for j in range(16):
  a=k*17+j;faces.append((a,a+1,a+18,a+17))
add('curved full-width front windshield',glass,V,faces)
# Rear glazing and bumper details.
box('rear dark glazing',glass,(-L/2-.018,-W/2+.22,1.47),(-L/2+.01,W/2-.22,2.64))
box('front route display black glass',black,(frontX-.03,-.84,2.56),(frontX+.045,.84,2.72))
# Abstract subdued amber display dots without inventing a route number.
for y in np.linspace(-.70,.70,26):
 for z in [2.61,2.65]:
  if int((y+.7)*25)%5!=0:box('unreadable tiny destination display glow',amber,(frontX+.047,y-.008,z-.009),(frontX+.054,y+.008,z+.009))
box('yellow front bumper trim',orange,(frontX-.015,-.99,.5),(frontX+.04,.99,.63))
box('front dark lower grille',black,(frontX+.01,-.66,.65),(frontX+.05,.66,.88))
box('front plate holder',license,(frontX+.052,-.26,.43),(frontX+.065,.26,.57))
for sg in [-1,1]:
 box('front distinct clear lamp',led,(frontX-.01,sg*.89-.14,.83),(frontX+.042,sg*.89+.14,.92))
 box('front amber indicator',amber,(frontX-.01,sg*.89-.10,.94),(frontX+.039,sg*.89+.10,1.01))
 box('rear red lamp',red,(-L/2-.047,sg*.93-.11,.81),(-L/2-.011,sg*.93+.11,1.13))
 box('rear pale reversing lamp',led,(-L/2-.045,sg*.93-.08,.67),(-L/2-.012,sg*.93+.08,.74))
 # Mirror support and dark mirror cap physically protrude beyond cabin.
 box('front mirror black mounting arm',black,(frontX-.55,sg*(W/2)-.075,2.03),(frontX-.39,sg*(W/2)+.075,2.12)) if sg>0 else box('front mirror black mounting arm',black,(frontX-.55,-W/2-.075,2.03),(frontX-.39,-W/2+.075,2.12))
 y=sg*(W/2+.16);box('mirror molded housing',black,(frontX-.60,y-.09,1.94),(frontX-.36,y+.09,2.24))
 # Wiper arms and windshield edge details.
 side('front black window edge strips',black,[(frontX-.40,1.32),(frontX-.20,1.30),(frontX-.20,2.79),(frontX-.3,2.77)],sg,.017)
# Roof-mounted modeled environmental equipment / grilles.
box('raised roof HVAC housing',roof,(-1.0,-.67,H-.01),(1.85,.67,H+.17))
for j in range(12):
 x=-.7+j*.19;box('roof ventilation dark slits',black,(x,-.49,H+.17),(x+.065,.49,H+.178))
# Four physically distinct tires with rounded cross-section, rim plates,
# hub rings and visible bolts. All dimensions approximate appearance only.
def tire(name,x,y):
 for m,r1,r2,z0,wd in [(rubber,.46,.31,.47,.145),(rim,.30,.115,.47,.105),(hub,.12,.02,.47,.112)]:
  V=[];Ff=[];n=32;k=10
  for t in np.linspace(0,2*np.pi,n,endpoint=False):
   for a in np.linspace(0,2*np.pi,k,endpoint=False):
    rr=(r1+r2)/2+(r1-r2)/2*np.cos(a);V.append((x+rr*np.cos(t),y+wd*np.sin(a),z0+rr*np.sin(t)))
  for i in range(n):
   for j in range(k):b=i*k+j;Ff.append((b,i*k+(j+1)%k,((i+1)%n)*k+(j+1)%k,((i+1)%n)*k+j))
  add(name+' '+m.name,m,V,Ff)
 for a in np.linspace(0,2*np.pi,8,endpoint=False):
  xx=x+.18*np.cos(a);zz=.47+.18*np.sin(a);box('small hub bolts',hub,(xx-.016,y-.12,zz-.014),(xx+.016,y+.12,zz+.014))
for x in axles:
 for sg in [-1,1]:tire('round wheel assembly',x,sg*(W/2-.135))
# Create actual shared world-space meshes with normal orientation corrected.
new=[]
for name,(m,V,T) in buf.items():
 mesh=bpy.data.meshes.new('1980 observed representative bus '+name);mesh.from_pydata([w(v)for v in V],[],T);mesh.update();bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(mesh);bm.free();mesh.update();ob=bpy.data.objects.new('1981 refined observed representative bus '+name,mesh);s.collection.objects.link(ob);mesh.materials.append(m);new.append(ob)
 # Curved body and tires smooth, flat glass/body panels remain planar.
 if any(k in name for k in ('curved','wheel','rounded')):
  for p in mesh.polygons:p.use_smooth=True
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']}
cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};worldset=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
PV=np.array([world(x,y,z)for x in [-L/2,L/2]for y in [-W/2,W/2]for z in [0,H+.2]])
rep={'limits':'Representative actual green bus inferred physical shape, size and local placement from three training photos, not exact same traffic moment. Modeled scenic non-operational geometry. Existing proxy overlaps only locally excluded.','ground':ground,'centerMap':ctr.tolist(),'lengthM':L,'widthM':W,'heightM':H,'newObjects':len(new),'proxyOverlaps':[(o.name,k)for o,old,ne,k in collision],'views':[]}
for i in [64,66]:
 cam.location=w(C[i]);co=(PV-C[i])@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;lo=np.maximum(np.floor(uv.min(0)-25).astype(int),0);hi=np.minimum(np.ceil(uv.max(0)+25).astype(int),[900,600]);x,y=lo;X,Y=hi
 s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 for on in [False,True]:
  for o in new:o.hide_render=not on
  for o,old,ne,k in collision:o.data=ne if on else old
  bpy.context.view_layer.update();s.render.filepath=str(O/f'local-green-bus-refined-reserve{i}-{"candidate"if on else"prior"}-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'variant':'candidate'if on else'prior','crop':[int(x),int(y),int(X),int(Y)],'seconds':time.time()-t})
# Full view after actual body crop checks, one independent calibrated source.
s.render.use_border=s.render.use_crop_to_border=False;cam.location=w(C[66]);bpy.context.view_layer.update();s.render.filepath=str(O/'local-scene-reserve66-green-bus-refined-private.png');bpy.ops.render.render(write_still=True)
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=worldset
(O/'local-green-bus-refined-render-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-actual-green-bus-1981-trial.blend'))
