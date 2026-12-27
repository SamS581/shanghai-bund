"""Reconstruct south-facing scenery: observed lamp spacing, bounded stone deck fill, rail, moored visual vessels.
The vessels are static appearance-only scenery; no ferry boarding/navigation, internal systems or operational functionality.
Source-fitted landmarks plus clearly inferred unseen surfaces; independent forward reserve renders before selection."""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-forward-source-1868';O=J/'signal-forward-visual-context-1876';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];terr=bpy.data.objects['1656 continuous graded mapped terrain'];bpy.context.view_layer.update()
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};rr=json.load(open(J/'signal-forward-rail-fit-1874/forward-rail-fit-public.json'));bb=json.load(open(J/'signal-forward-boats-fit-1870/forward-boats-fit-public.json'))
L=np.array([rr['pointsXYZ'][f'L{i}_shade']for i in range(1,5)]);B={k:np.array(v)for k,v in bb['pointsXYZ'].items()}
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(xz,y):return np.array([xz[0],y,xz[1]])
def ground(o,p):
 iv=o.matrix_world.inverted();ok,k,n,i=o.ray_cast(iv@w([p[0],9,p[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);return float((o.matrix_world@k).z)if ok else None
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
crop=[0,400,1100,850];res=[74,76,78];rep={'limits':'Measured four shade centers and source boat landmarks. Rail profiles, pavement fill, hulls, moorings and further visual tree locations inferred, not surveyed. No new navigation or ferry functionality. Reserved 74/76/78 source colors excluded.','cropXYXY':crop,'reserves':res,'views':[]}
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':name,'seconds':time.time()-t});(O/'forward-context-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:
 if not (O/f'{i}-baseline.png').exists():look(i);render(f'{i}-baseline')
def mat(n,col,rough=.65,metal=0,emit=0):
 m=bpy.data.materials.new('1876 '+n);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if emit:b.inputs['Emission Color'].default_value=(*col,1);b.inputs['Emission Strength'].default_value=emit
 return m
stone=mat('weathered pale waterfront granite',(.40,.41,.40),.87);metal=mat('dark painted rail steel',(.036,.044,.044),.40,.40);slab=mat('grey physical pavement context',(.32,.33,.34),.86);stripe=mat('dark grey transverse paving bands',(.17,.18,.19),.9);yellow=mat('worn yellow safety edge',(.62,.53,.10),.85);shade=mat('warm frosted lantern glass',(.76,.63,.28),.46,0,1.3);cap=mat('dark shade cap',(.093,.083,.065),.45,.25);hull=mat('white off-white hull coating',(.65,.67,.62),.39);waterBand=mat('dark navy hull band',(.024,.045,.068),.43,.06);glass=mat('deep blue tinted cabin glass',(.035,.075,.095),.20,.25);deckGreen=mat('muted green non-slip roof deck',(.23,.31,.19),.82);orange=mat('dull orange roof accent',(.62,.16,.050),.50);black=mat('rubber fender dark',(.025,.024,.021),.85);red=mat('small red flag appearance',(.55,.025,.020),.75)
mats=[stone,metal,slab,stripe,yellow,shade,cap,hull,waterBand,glass,deckGreen,orange,black,red];V=[];F=[];M=[]
def face(p,mi,out=None):
 a=np.asarray(p,dtype=float);i=len(V);V.extend(a.tolist());f=list(range(i,i+len(a)))
 if out is not None and np.cross(a[1]-a[0],a[2]-a[0])@out<0:f=f[::-1]
 F.append(f);M.append(mi)
def box(o,du,dv,dz,mi):
 o,du,dv,dz=map(np.asarray,(o,du,dv,dz));v=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);ce=v.mean(0)
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:face(v[list(q)],mi,v[list(q)].mean(0)-ce)
def beam(a,b,r,mi,sides=8,r2=None):
 a,b=np.array(a),np.array(b);u=b-a;ln=np.linalg.norm(u)
 if ln<1e-5:return
 u/=ln;v=np.cross(u,[0,1,0]if abs(u[1])<.9 else [1,0,0]);v/=np.linalg.norm(v);z=np.cross(u,v);r2=r if r2 is None else r2
 R=[a+r*(v*math.cos(t)+z*math.sin(t))for t in np.linspace(0,2*np.pi,sides,endpoint=False)];S=[b+r2*(v*math.cos(t)+z*math.sin(t))for t in np.linspace(0,2*np.pi,sides,endpoint=False)]
 for k in range(sides):j=(k+1)%sides;face([R[k],R[j],S[j],S[k]],mi,(R[k]+R[j])/2-a)
 face(R,mi,-u);face(S,mi,u)
start=L[0,[0,2]];end=L[-1,[0,2]];t=end-start;length=np.linalg.norm(t);t/=length;n=np.array([t[1],-t[0]]) # positive riverward
def railP(q,d=0):return start+t*q-n*d
# The existing deck misses two lamps and the final upper landing. Fill only cells with missing deck support in the source-visible bounded area.
def surface(q,d):
 p=railP(q,d);g=ground(deck,p)
 if g is not None:return g-.012
 # Retain existing grade where close; inferred contour continuation elsewhere.
 for dd in (.5,1.,1.5,2.,3.,4.5,6.):
  g=ground(deck,railP(q,d+dd))
  if g is not None:return g-.034*dd
 # Upper surface at final lamp is from measured shade y minus source-constrained ~4m pole/stone pier height.
 return float(np.interp(q,[0,length/3,2*length/3,length+4],[-2.269,-2.42,-2.44,-2.85])+.034*d)
patch=0.;cells=0
for q in np.arange(-1.,length+4,.75):
 for d in np.arange(0,15.0,.75):
  if ground(deck,railP(q+.375,d+.375)) is not None:continue
  vals=[xyz(railP(x,y),surface(x,y))for x,y in [(q,d),(q+.75,d),(q+.75,d+.75),(q,d+.75)]]
  mi=3 if ((q+1.)%7.8)<.86 else 2;face(vals,mi,[0,1,0]);cells+=1;patch+=.75*.75
# Continuous source-lamp aligned river railing between the fitted piers.
for q in np.arange(-1,length+4,.70):
 p=railP(q);p2=railP(min(q+.70,length+4));g=surface(q,.04);g2=surface(min(q+.70,length+4),.04)
 for hz,r in [(1.08,.045),(.82,.022),(.55,.022),(.28,.022)]:beam(xyz(p,g+hz),xyz(p2,g2+hz),r,1)
 beam(xyz(p,g+.08),xyz(p,g+1.08),.027,1)
 # continuous lower stone coping ties visually to physical deck and bank wall
 box(xyz(p-n*.08,g-.18),xyz(t*.70,0),xyz(n*.16,0),[0,.15,0],0)
 # narrow physical yellow line 1.55m inland, close to source stripe track
 pp=railP(q,1.55);pp2=railP(q+.70,1.55);face([xyz(pp,surface(q,1.55)+.018),xyz(pp2,surface(q+.70,1.55)+.018),xyz(pp2-n*.085,surface(q+.70,1.635)+.018),xyz(pp-n*.085,surface(q,1.635)+.018)],4,[0,1,0])
for i,P in enumerate(L):
 p=P[[0,2]];q=float((p-start)@t);g=surface(q,0.);top=P[1]
 box(xyz(p-t*.48-n*.36,g-.05),xyz(t*.96,0),xyz(n*.72,0),[0,.76,0],0)
 box(xyz(p-t*.52-n*.40,g+.71),xyz(t*1.04,0),xyz(n*.80,0),[0,.10,0],0)
 beam(xyz(p,g+.81),xyz(p,top-.23),.053,1,12,.038);beam(xyz(p,top-.24),xyz(p,top+.24),.136,5,6,.18);beam(xyz(p,top+.24),xyz(p,top+.28),.20,6,12,.187)
rep['deckFillCells']=cells;rep['inferredDeckAreaM2']=patch;rep['measuredShadeCenters']=L.tolist();rep['railLongitudinalM']=length+5
# Boats are static visual-only; hull geometry below waterline and approximate obscured lengths.
water=-10.44;wt=np.array([.60,.80]);ws=np.array([-wt[1],wt[0]])
def loc(P,t0,side,y):return xyz(P+wt*t0+ws*side,y)
def vessel(P,l,wid,orangeTrim=True):
 # hull loft with wider aft and flared upper edge, no real engineering.
 rings=[(0,.02),(1.6,wid*.28),(4,wid*.47),(l*.68,wid*.50),(l*.95,wid*.45),(l,wid*.36)]
 for i,(q,r) in enumerate(rings[:-1]):
  q2,r2=rings[i+1]
  for sg in (-1,1):
   face([loc(P,q,sg*r*.68,water-.48),loc(P,q2,sg*r2*.68,water-.48),loc(P,q2,sg*r2,water+1.78),loc(P,q,sg*r,water+1.78)],7)
   face([loc(P,q,sg*r*.95,water+.78),loc(P,q2,sg*r2*.95,water+.78),loc(P,q2,sg*r2*.96,water+.94),loc(P,q,sg*r*.96,water+.94)],8)
  face([loc(P,q,-r,water+1.78),loc(P,q2,-r2,water+1.78),loc(P,q2,r2,water+1.78),loc(P,q,r,water+1.78)],7,[0,1,0])
 # sloped forward glazing and roof, side windows
 a,b=3.0,l*.72;ww=wid*.39;floor=water+1.8;roof=water+4.3
 face([loc(P,a,-ww,floor),loc(P,a,ww,floor),loc(P,a+1.5,ww*.92,roof-.28),loc(P,a+1.5,-ww*.92,roof-.28)],9)
 for sg in (-1,1):
  face([loc(P,a,sg*ww,floor),loc(P,b,sg*ww,floor),loc(P,b,sg*ww,roof-.28),loc(P,a+1.5,sg*ww*.92,roof-.28)],7)
  for x in np.arange(a+1.8,b-.7,1.6):face([loc(P,x,sg*ww*1.004,floor+.55),loc(P,x+1.25,sg*ww*1.004,floor+.55),loc(P,x+1.25,sg*ww*1.004,roof-.40),loc(P,x,sg*ww*1.004,roof-.40)],9)
 box(loc(P,a+1.42,-ww,roof-.23),xyz(wt*(b-a-1.42),0),xyz(ws*ww*2,0),[0,.18,0],7)
 if orangeTrim:box(loc(P,a+2.0,-ww*.8,roof+.02),xyz(wt*2.1,0),xyz(ws*ww*1.6,0),[0,.10,0],11)
 # visible period-neutral canopy top truss and antenna shapes, decorative only.
 for x in (a+2.5,b-1.0):
  beam(loc(P,x,-ww*.85,roof),loc(P,x,-ww*.85,roof+.65),.035,1);beam(loc(P,x,ww*.85,roof),loc(P,x,ww*.85,roof+.65),.035,1);beam(loc(P,x,-ww*.85,roof+.65),loc(P,x,ww*.85,roof+.65),.033,1)
 for x in (4.,8.,12.):beam(loc(P,x,-wid*.51,water+.65),loc(P,x,-wid*.51,water+1.1),.13,12,10)
vessel(B['outerBoatBowTip'][[0,2]]+ws*1.3,16.,4.8,True);vessel(B['outerBoatBowTip'][[0,2]]+ws*6.7+wt*1.3,15.0,4.5,False)
# Low white floating scenery with dark sloped front windows and green top, based on the inner observed platform.
def floatUnit(P,l,wid,top):
 box(loc(P,0,-wid/2,water-.20),xyz(wt*l,0),xyz(ws*wid,0),[0,1.32,0],8)
 box(loc(P,1.0,-wid/2,water+1.0),xyz(wt*(l-1),0),xyz(ws*wid,0),[0,top-water-1,0],7)
 # front slope and dark glazing framed in white
 face([loc(P,0,-wid/2,water+1.15),loc(P,0,wid/2,water+1.15),loc(P,1.0,wid/2,top),loc(P,1.0,-wid/2,top)],7)
 face([loc(P,.13,-wid*.31,water+1.40),loc(P,.13,wid*.31,water+1.40),loc(P,.89,wid*.31,top-.28),loc(P,.89,-wid*.31,top-.28)],9)
 for sg in (-1,1):
  for x in np.arange(2.,l-2.,2.7):face([loc(P,x,sg*wid*.504,water+1.6),loc(P,x+2.05,sg*wid*.504,water+1.6),loc(P,x+2.05,sg*wid*.504,top-.35),loc(P,x,sg*wid*.504,top-.35)],9)
  beam(loc(P,1.,sg*wid*.46,top+.62),loc(P,l-.4,sg*wid*.46,top+.62),.022,1)
  for x in np.arange(1,l,1.8):beam(loc(P,x,sg*wid*.46,top),loc(P,x,sg*wid*.46,top+.62),.019,1)
 box(loc(P,1.25,-wid*.43,top+.012),xyz(wt*(l-2.),0),xyz(ws*wid*.86,0),[0,.025,0],10)
 box(loc(P,l*.62,-wid*.33,top),xyz(wt*3.4,0),xyz(ws*wid*.66,0),[0,1.15,0],7)
 for sg in (-1,1):beam(loc(P,l*.82,sg*wid*.39,top),loc(P,l*.82,sg*wid*.39,top+2.1),.025,1)
 face([loc(P,l*.82,-wid*.39,top+1.25),loc(P,l*.82+.65,-wid*.39,top+1.25),loc(P,l*.82+.65,-wid*.39,top+1.82),loc(P,l*.82,-wid*.39,top+1.82)],13)
p0=B['innerFloatingFrontWindowLeft'][[0,2]];p1=B['innerFloatingFrontWindowRight'][[0,2]];p=(p0+p1)/2-wt*.65
for k,(delta,l,wid,top) in enumerate([(0,23.,8.,-6.18),(25.5,26.,8.4,-6.05),(54.5,21.,7.6,-6.35),(78.,24.,7.8,-6.1)]):floatUnit(p+wt*delta,l,wid,top)
rep['visualBoatCount']=2;rep['visualFloatingUnitCount']=4
me=bpy.data.meshes.new('1876 fixed forward waterfront scene');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for f,i in zip(me.polygons,M):f.material_index=i
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['newFaces']=len(F)
for i in res:look(i);render(f'{i}-candidate')
# actual forward eye, optional visitors off, so static geometry judged separately
p0=np.array([240.,582.3]);gy=ground(deck,p0);assert gy is not None;C=xyz(p0,gy+1.65);target=C+np.array([.57*25,.65,.82*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;s.cycles.samples=32;render('eye-forward')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-forward-context-1876.blend'))
