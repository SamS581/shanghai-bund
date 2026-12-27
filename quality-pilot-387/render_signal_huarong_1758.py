"""Physical Huarong replacement on exact disconnected mapped footprint; independent actual reserve views."""
import bpy,numpy as np,json,time,runpy,bmesh
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-soho-context-candidate';B=J/'signal-south-huarong-1757';O=J/'signal-huarong-render-1758';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera;ag=json.load(open(B/'huarong-context-public.json'));fit=json.load(open(B/'huarong-roof-fit-public.json'));plan=json.load(open(A/'comparison-camera-plan.json'))
# Fixed broad crop and static silhouette mask based on whole reserve images, frozen before candidate render.
masks={'1778329123243485':[(525,219),(534,204),(536,199),(550,188),(568,176),(583,184),(597,185),(599,200),(578,202),(565,208),(550,216),(541,223)],'4152828981687626':[(533,196),(536,190),(550,177),(570,167),(584,174),(590,179),(586,189),(576,193),(563,201),(551,207),(539,205)]};crop=[495,150,635,250]
res=runpy.run_path(str(B/'isolate_huarong_proxy.py'))['result'];assert res['status']=='unique exact disconnected proxy';assert len(res['face_indices'])==10
match=next(x for x in res['components'] if x['match'])
rep={'limits':'Exact OSM mapped irregular footprint, native source-fitted apex and junctions; main cornice fit conditionally to the mapped wall from four training photos; window spacing is approximate. No holdout fit or photo billboard.','isolation':match,'actualViews':[],'globalStaticPolygons':masks,'cropXYXY':crop}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(q):
 c.location=w(q['camera_xyz']);c.rotation_euler=(w(q['target_xyz'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['resolution'];c.data.lens=36*q['focal_px']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 fp=O/(lab+'.png');s.render.filepath=str(fp);t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'huarong-render-public.json').write_text(json.dumps(rep,indent=2))
for k in masks:
 import shutil
 shutil.copyfile(J/'signal-huarong-render-1757'/(k+'-baseline.png'),O/(k+'-baseline.png'))
p=bpy.data.objects[res['object']]
if p.data.users>1:p.data=p.data.copy()
bm=bmesh.new();bm.from_mesh(p.data);bm.faces.ensure_lookup_table();before=len(bm.faces);bmesh.ops.delete(bm,geom=[bm.faces[i]for i in res['face_indices']],context='FACES_ONLY');assert len(bm.faces)==before-10;bm.to_mesh(p.data);bm.free();p.data.update()
P=np.array(ag['actual_polygon_xz']);ground=match['baseY'];roof=json.load(open(B/'huarong-cornice-fit-public.json'))['fitY']
ap=np.asarray(fit['features']['apex']['worldXYZ']);left=np.asarray(fit['features']['left_eave']['worldXYZ']);right=np.asarray(fit['features']['right_pyramid_eave']['worldXYZ'])
u=P[5]-P[4];u/=np.linalg.norm(u);v=np.array([-u[1],u[0]]);ctr=ap[[0,2]]
V=[];F=[];M=[]
def v3(xz,y):return np.array([xz[0],y,xz[1]])
def loc(a,b,y):return v3(ctr+a*u+b*v,y)
def face(q,mat,normal=None):
 q=np.array(q);off=len(V)
 if normal is not None and np.cross(q[1]-q[0],q[2]-q[0])@normal<0:q=q[::-1]
 V.extend(q.tolist())
 for i in range(1,len(q)-1):F.append([off,off+i,off+i+1]);M.append(mat)
def box(o,du,dv,dz,mat):
 o,du,dv,dz=map(np.asarray,(o,du,dv,dz));vv=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);ce=vv.mean(0)
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:z=vv[list(q)];face(z,mat,z.mean(0)-ce)
def prism(poly,z0,z1,mat,capmat=None):
 # Tessellate nonconvex footprint rather than filling its recess with a rectangular proxy.
 va=[v3(x,z0)for x in poly];vb=[v3(x,z1)for x in poly]
 for tri in tessellate_polygon([[w(x)for x in vb]]):
  # Blender tessellation yields sequence indices in current build; support vector convention as well.
  if isinstance(tri[0],int):q=[vb[i]for i in tri]
  else:q=[[x.x,x.z,-x.y]for x in tri]
  face(q,mat if capmat is None else capmat,[0,1,0])
 sign=np.sign(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1)))
 for i,(a,b) in enumerate(zip(poly,np.roll(poly,-1,axis=0))):
  ee=b-a;nn=np.array([ee[1],-ee[0]])*sign;face([va[i],va[(i+1)%len(poly)],vb[(i+1)%len(poly)],vb[i]],mat,v3(nn,0))
  yield a,b,nn/np.linalg.norm(nn)
edges=list(prism(P,ground,roof,0,2))
def edgebox(a,e,n,x,y,ln,h,depth,mi,offset=.015):box(v3(a+e*x+n*offset,y),v3(e*ln,0),v3(n*depth,0),[0,h,0],mi)
for a,b,n in edges:
 e=b-a;L=np.linalg.norm(e);e/=L
 for z,h,dep in [(roof-1.1,.65,.40),(roof-.28,.30,.54),(roof-5.7,.48,.22),(ground+4.1,.40,.19),(ground+8.0,.26,.15)]:
  edgebox(a,e,n,0,z,L,h,dep,1)
 num=max(1,int(L/3.0));bay=L/num
 for k in range(num):
  x=k*bay
  for y in np.arange(ground+4.8,roof-3.3,3.6):
   edgebox(a,e,n,x+bay*.23,y,bay*.54,2.17,.045,3,.025)
   edgebox(a,e,n,x+bay*.17,y-.14,bay*.66,.13,.16,1,.04)
   edgebox(a,e,n,x+bay*.17,y+2.18,bay*.66,.13,.14,1,.04)
   edgebox(a,e,n,x+bay*.16,y,bay*.06,2.18,.14,1,.04)
   edgebox(a,e,n,x+bay*.78,y,bay*.06,2.18,.14,1,.04)
 # pilaster at alternating bays
 for k in range(0,num+1,2):
  edgebox(a,e,n,min(k*bay,L-.25),ground+.6,.25,roof-ground-1.6,.12,1)
# Upper attic pavilion, centered on observed pyramid. Roof four corners are bounded estimates,
# one low corner uses measured eave junction exactly. Rear/side corners not claimed as surveyed.
baseA,baseB,baseC,baseD=[loc(a,b,y)for a,b,y in [(-9,-9,43.56),(7.94,-9.02,43.5656),(6.14,7.094,43.56),(-9,7.1,43.56)]]
upper=np.array([x[[0,2]]for x in (baseA,baseB,baseC,baseD)])
for a,b,n in prism(upper,roof,43.56,0,2):
 e=b-a;L=np.linalg.norm(e);e/=L
 edgebox(a,e,n,0,42.9,L,.57,.38,1)
 edgebox(a,e,n,0,38.0,L,.46,.29,1)
 count=max(2,int(L/2.9));bay=L/count
 for q in range(count):
  edgebox(a,e,n,q*bay+bay*.2,39.0,bay*.60,2.6,.055,3,.03)
  edgebox(a,e,n,q*bay+bay*.12,38.85,bay*.76,.2,.14,1,.03)
corn=[baseA,baseB,baseC,baseD];corn[1]=left
for i in range(4):
 a,b=corn[i],corn[(i+1)%4];face([a,b,ap],4,[0,1,0])
 # pale narrow ribs along roof face, not a photographic overlay
 for f in np.linspace(0,1,6):
  start=a+(b-a)*f;end=ap;direction=end-start;side=np.cross(direction,[0,1,0]);side/=np.linalg.norm(side)
  face([start-side*.065+[0,.035,0],start+side*.065+[0,.035,0],end+side*.065+[0,.035,0],end-side*.065+[0,.035,0]],5,[0,1,0])
# Rounded neighboring roof extension, constrained by measured right roof transition; shape approximate.
# Place adjoining curved roof behind the pavilion, with its crest at the observed junction height.
poly=np.array([loc(a,b,0)[[0,2]]for a,b in [(5.9,5.8),(15.2,5.8),(15.2,13.0),(5.9,13.0)]])
for a,b,n in prism(poly,roof,43.6,0,2):
 e=b-a;L=np.linalg.norm(e);e/=L;edgebox(a,e,n,0,42.95,L,.5,.22,1)
for a0,a1 in zip(np.linspace(5.9,15.2,9)[:-1],np.linspace(5.9,15.2,9)[1:]):
 def arc(a,b):return loc(a,b,43.6+(right[1]-43.6)*np.sqrt(max(0,1-((b-9.4)/3.6)**2))*max(0.0,1-.045*(a-6.14)**2))
 for b0,b1 in zip(np.linspace(5.8,13.,13)[:-1],np.linspace(5.8,13.,13)[1:]):
  face([arc(a0,b0),arc(a1,b0),arc(a1,b1),arc(a0,b1)],4,[0,1,0])
def pm(name,rgb,rough,metal):
 m=bpy.data.materials.new('1757 Huarong '+name);m.use_nodes=True;b=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
mats=[pm('warm gray stone',[.42,.36,.30],.78,0),pm('light cut stone band',[.58,.50,.42],.67,0),pm('flat dark roof',[.10,.095,.09],.8,0),pm('muted cool window recess',[.11,.13,.14],.37,.15),pm('dark steel glazing roof',[.055,.075,.085],.41,.24),pm('pyramid roof ribs',[.39,.38,.35],.53,.25)]
me=bpy.data.meshes.new('1757 Huarong photograph constrained structure');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for q,mi in zip(me.polygons,M):q.material_index=mi
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['physicalTriangles']=len(F);rep['mainCorniceY']=roof;rep['apexWorldXYZ']=ap.tolist();rep['upperPavilionFootprintXZ']=upper.tolist();rep['mappedOutlineXZ']=P.tolist()
for k in masks:look(plan[k]);render(k+'-physical')
s.render.use_border=False;s.render.use_crop_to_border=False;v=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][0];C0=np.array(v['xyz']);T=C0.copy();T[[0,2]]+=np.array([.4817454,.8763112])*20;T[1]+=.4;c.location=w(C0);c.rotation_euler=(w(T)-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*520/900;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-southwalk');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-huarong-1758.blend'))
