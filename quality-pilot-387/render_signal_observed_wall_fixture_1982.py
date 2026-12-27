"""Physical scenic white-head pole and gray support visible in historic
street captures. No operational electronics, camera optics or mechanisms.
Its measured station is behind the original modeled narrow cap; add a
bounded inferred rear stone platform only where source evidence supports it.
Actual source reserve crops and a translated walking view."""
import bpy,numpy as np,json,time,math,bmesh
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load(open(O/'wall-fixture-geometry-private.json'));W=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];S=json.load(open(O/'stairwell-actual-display-geometry-private.json'));s=bpy.context.scene;cam=s.camera
P=np.array(W['planeOrigin']);U=np.array(W['horizontalAxis']);N=np.array(W['frontNormal']);up=np.array([0.,1.,0.]);base,top,glow=np.array(D['worldPoints']);height=top[1]-base[1];u=float(D['baseWallU']);depth=float(D['baseWallDepth'])
assert abs(D['baseTopDifference'])<.13 and -2.1<depth<-.5
def w(a):return Vector((a[0],-a[2],a[1]))
def capheight(u):return W['leftTop']+(W['rightTop']-W['leftTop'])*(u-W['leftU'])/(W['rightU']-W['leftU'])
def at(u,v,z):q=P+U*u+N*v;q[1]=z;return q
deps=bpy.context.evaluated_depsgraph_get()
# Check actual support under projected pole; if no modeled cap, the source
# shows a rear platform with flat gray paving. Need provide a capped solid,
# not levitate a fixture. Leave the directly measured front intact.
hit,loc,normal,ix,obj,ma=s.ray_cast(deps,w(base+up*2),Vector((0,0,-1)),distance=9)
support={'hit':obj.name if hit else None,'heightRelativeM':float(loc.z-base[1])if hit else None}
print('REAR SUPPORT',support,flush=True)
def mat(n,col,rough=.55,met=.0,em=0):
 m=bpy.data.materials.new('1982 observed pole '+n);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=met;b.inputs['Emission Color'].default_value=(*col,1);b.inputs['Emission Strength'].default_value=em;return m
dark=mat('gray galvanized scenic steel',(.21,.234,.235),.48,.42);trim=mat('dark gray mounting collar',(.09,.105,.105),.6,.38);white=mat('off-white rectangular visible housing',(.72,.74,.69),.55,.04);black=mat('dark opaque mounting surfaces',(.032,.039,.040),.59,.2);lit=mat('seen pale green white luminous surface',(.85,1.,.68),.36,.0,2.8);concrete=bpy.data.materials['1980 inferred matching gray retaining stone'];cap=bpy.data.materials['1980 stone coping inferred pale']
new=[]
def mesh(name,V,F,m):
 q=bpy.data.meshes.new('1982 '+name);q.from_pydata([w(v)for v in V],[],F);q.update();bm=bmesh.new();bm.from_mesh(q);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(q);bm.free();q.update();o=bpy.data.objects.new('1982 '+name,q);s.collection.objects.link(o);q.materials.append(m);new.append(o);return o
faces=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]
def box(name,p,m,x,y,z):
 V=[p+U*i*x+N*j*y+up*k*z for k in [-1,1] for j in [-1,1] for i in [-1,1]]
 return mesh(name,V,faces,m)
def cylinder(name,p0,p1,r,m,sides=12):
 v=p1-p0;v/=np.linalg.norm(v);a=np.cross(v,U)
 if np.linalg.norm(a)<.1:a=np.cross(v,N)
 a/=np.linalg.norm(a);b=np.cross(v,a);V=[p+r*(np.cos(t)*a+np.sin(t)*b) for p in [p0,p1] for t in np.linspace(0,2*np.pi,sides,endpoint=False)]
 F=[(i,(i+1)%sides,(i+1)%sides+sides,i+sides)for i in range(sides)]+[tuple(range(sides-1,-1,-1)),tuple(range(sides,2*sides))]
 o=mesh(name,V,F,m)
 for p in o.data.polygons:
  if len(p.vertices)==4:p.use_smooth=True
 return o
# The physical rear cap is a shallow stone slab with bounded approximate rear
# support beneath it. If source-informed pole position is already supported,
# omit this inferred extension.
if not hit or abs(loc.z-base[1])>.18:
 u0,u1=u-.85,u+.85;d0=-W['thicknessInferredM']+.03;d1=depth-.28
 V=[at(a,b,capheight(a)+hh)for hh in [-.15,.008]for b in [d0,d1]for a in [u0,u1]]
 mesh('bounded inferred rear stone platform under observed pole',V,faces,cap)
 # Support column down to existing model floor where visible, no fictitious
 # enclosed building volume; source only constrains the upper platform.
 zG=float(loc.z)if hit else float(W['groundCandidateM'])
 zG=min(zG,capheight(u)-.3)
 c=at(u,depth-.04,(zG+capheight(u)-.15)/2)
 box('inferred rear stone support under measured pole base',c,concrete,.32,.27,(capheight(u)-.15-zG)/2)
base[1]=capheight(u)+.012
# Actual gray rectangular pole and small base slab. Thin non-functional
# white head housings arranged to match visible silhouette.
box('observed shallow dark pole foot plate',base+up*.018,trim,.20,.16,.024)
box('observed vertical gray pole',base+up*height*.5,dark,.075,.073,height*.5)
box('dark upper pole support plate',base+up*(height+.025),trim,.13,.12,.037)
posttop=base+up*height
cylinder('scene visible short silver stem',posttop,base+up*(height+.86),.048,dark)
box('lower white visible rounded lamp block',base+up*(height+.37),lit,.12,.085,.19)
box('upper opaque white head rectangular visible shape',base+U*.095+up*(height+.96),white,.13,.10,.23)
box('second upper opaque pale vertical housing',base-U*.15+N*.035+up*(height+.91),white,.08,.076,.20)
box('upper bright rim',base+U*.12+N*.095+up*(height+.85),lit,.065,.035,.12)
box('upper slim pale rectangular cap',base+up*(height+1.37),white,.075,.065,.27)
box('upper black recessed band',base+N*.106+up*(height+.70),black,.14,.027,.044)
for a in [-1,1]:
 box('small static white side protrusion '+str(a),base+U*.20*a+N*.018+up*(height+.64),white,.081,.063,.05)
 box('dark scenic contact plate '+str(a),base+U*.20*a+N*.070+up*(height+.64),black,.046,.018,.025)
# Inferred white localized area glow in dusk, not measured photometry.
L=bpy.data.lights.new('1982 inferred small visible pole glow','POINT');L.energy=7;L.color=(.84,1.,.71);L.shadow_soft_size=.14
o=bpy.data.objects.new(L.name,L);s.collection.objects.link(o);o.location=w(base+N*.19+up*(height+.45));new.append(o)
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();h,loc,no,ix,o,ma=s.ray_cast(deps,w(base+up*.18+U*.18),Vector((0,0,-1)),distance=.6)
assert h and loc.z>base[1]-.2
support['after']=o.name;support['afterHeightRelativeM']=float(loc.z-base[1])
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};worldset=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
views=[]
for i in [64,66]:
 cam.location=w(C[i]);pts=np.array([base+up*z+U*t+N*d for z in [0,height+1.8]for t in [-.72,.72]for d in [-.4,.4]])
 co=(pts-C[i])@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;x,y=np.maximum(np.floor(uv.min(0)-12).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+12).astype(int),[900,600]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 for on in [False,True]:
  for o in new:o.hide_render=not on
  bpy.context.view_layer.update();s.render.filepath=str(O/f'wall-fixture-reserve{i}-{"candidate" if on else "prior"}-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'wholePhotoReserve':i,'crop':list(map(int,[x,y,X,Y])),'variant':'candidate'if on else'prior','seconds':time.time()-t})
# Actual translated walk, same scene not photo.
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=26
for i in [67]:
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for k in range(25):
  hit,p0,no,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not hit:break
  if no.z>.7 and p0.z<C[i,1]-.25 and 'guard' not in o.name.lower():z=float(p0.z);break
  start=p0+dr*.01
 assert z is not None
 cam.location=w(C[i]);cam.location.z=z+1.65;cam.rotation_euler=(w(np.array(S['logo']['center']))-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();s.render.filepath=str(O/'wall-fixture-eye67-private.png');bpy.ops.render.render(write_still=True)
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=worldset
(O/'wall-fixture-render-public.json').write_text(json.dumps({'limits':'Actual scenic observed pole and non-operational white housings. Behind-wall stone support and luminous intensity inferred.','objects':len(new),'support':support,'heightOfGrayPoleM':height,'views':views},indent=2));bpy.ops.file.pack_all();bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-observed-wall-fixture-1982-trial.blend'))
