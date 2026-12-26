"""Actual floor rays and shifted pane-center renders for source-informed
glass gallery. Previous 1595 views stood exactly on radial seam; keep
them as negative comparison, do not misrepresent seeing through floor."""
import bpy,json,math,numpy as np,time,sys
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_petal_gallery_1595.py').read_text();exec(compile(src.split('keys=sys.argv')[0],'gallery_1595','exec'));O=D/'actual-1601';O.mkdir(exist_ok=True);axis=np.array(a['axisXZ']);Y=a['worldFloorY'];inn=a['inferred']['innerGlassRadiusM'];mean=a['inferred']['meanOuterRadiusM']
for i,ob0 in enumerate(objects):ob0.hide_render=i not in [0,1,2,3,4,5,6]
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def first(pos,direction,dist):
 u=Vector(direction);pos=world(pos);end=pos+u*dist
 for _ in range(30):
  hit,pt,nn,idx,obj,_=s.ray_cast(dg,pos,u,distance=max(.02,(end-pos).length))
  if not hit:return 'no-hit'
  if obj.hide_render:pos=pt+u*.008;continue
  return obj.name
 return 'skip-limit'
def radius(t):return mean-.20*math.cos(24*t)
def pos(t,r,y):return np.array([axis[0]+r*math.cos(t),y,axis[1]+r*math.sin(t)])
counts={};bad=[];under={};opaque={}
for i in range(72):
 t=(i+.5)*2*math.pi/72
 for q in [.25,.5,.75]:
  r=inn+(radius(t)-inn)*q;n=first(pos(t,r,Y+1.65),(0,0,-1),2);counts[n]=counts.get(n,0)+1
  if n!='1595 petal group 0':bad.append([i,q,n])
  n=first(pos(t,r,Y-.075),(0,0,-1),1);under[n]=under.get(n,0)+1
 if i%3==1:
  n=first(pos(t,inn-.725,Y+1.65),(0,0,-1),2);opaque[n]=opaque.get(n,0)+1
rep={'glassRayCount':216,'firstVisibleFloorObjects':counts,'failedGlassRaySamples':bad,'underGlassWithin1M':under,'opaqueRayCount':24,'opaqueFloorObjects':opaque,'notes':'Actual scene raycast skipping render-hidden geometry; only material intersection not structural survey or verified public route.'};(O/'ray-audit-1601-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
cases=[('glass-pane-center-look-down',182.5,-.65),('glass-pane-center-west',187.5,-.18),('gallery-inner-walk',192.5,-.12)];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else [k for k,_,_ in cases];rows=[]
s.cycles.samples=14;s.cycles.adaptive_threshold=.08
for key,deg,pitch in cases:
 if key not in keys:continue
 t=math.radians(deg);r=inn-.7 if key=='gallery-inner-walk' else (inn+radius(t))*.5;c=pos(t,r,Y+1.65);radial=np.array([math.cos(t),0,math.sin(t)]);tangent=np.array([-math.sin(t),0,math.cos(t)]);fw=(tangent if key=='gallery-inner-walk'else radial)+[0,pitch,0];fw/=np.linalg.norm(fw)
 cam=s.camera;cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000
 s.render.filepath=str(O/(key+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'worldCameraXYZ':c.tolist(),'floorFirstVisibleObject':first(c,(0,0,-1),2.),'seconds':time.time()-t0,'actualRender':True,'limits':'Source-informed candidate only; city geometry, access and interior details approximate.'};rows.append(row);(O/'report-1601-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
