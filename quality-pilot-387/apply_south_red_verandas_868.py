"""China Merchants Building No.9: separate solid verandas, columns, brick
piers, arched apertures and gables anchored to two measured window tracks.
Native CC0 2025 detail on the cornice and gables; estimated depth from
visible architectural form. Old facade moved out only in candidate test.
Rear geometry remains inferred from map, no claimed full survey."""
import bpy, json, math, numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'south-red-facade-864'
r=json.load(open(d/'manual-865-public.json'))
C=np.array(r['lowerWindowPlaneCenterXZ']);E=np.array(r['eastNormalXZ']);T=np.array(r['alongAxisXZ'])
scale=r['horizontalDistanceBetweenWindowCentersM']/(1140-390)
# Height from bright first recessed veranda arch center at y~575.
def u(x):return (x-765)*scale
def h(y):return 1.645-(y-575)*scale
def vec(e,t,y):
 xz=C+e*E+t*T
 return (float(xz[0]),float(-xz[1]),float(y))
old=[o for o in bpy.data.objects if o.name.startswith('landmark 178408820 part ') or o.name=='solid building 178408820']
assert len(old)>2, len(old)
oldhide={o.name:o.hide_render for o in old}; oldbounds={}
for o in old:
 pts=np.array([tuple(o.matrix_world@Vector(v)) for v in o.bound_box]);xz=pts[:,[0,1]].copy();xz[:,1]*=-1
 oldbounds[o.name]={'east':[float(((xz-C)@E).min()),float(((xz-C)@E).max())],'along':[float(((xz-C)@T).min()),float(((xz-C)@T).max())],'height':[float(pts[:,2].min()),float(pts[:,2].max())]}
 o.hide_render=True
# Real unwarped photo regions serve only individual physically modeled parts.
tex=bpy.data.images.load(str(d/'rectified-867-day.jpg'),check_existing=True)
objects=[]
def mat(name,col,rough=.75,metal=0.,em=None,texture=False):
 m=bpy.data.materials.new('868 '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF')
 bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 n=m.node_tree.nodes;l=m.node_tree.links
 if texture:
  tx=n.new('ShaderNodeTexImage');tx.image=tex;tx.extension='CLIP';uv=n.new('ShaderNodeUVMap');uv.uv_map='Native';l.new(uv.outputs[0],tx.inputs[0]);l.new(tx.outputs['Color'],bs.inputs['Base Color'])
  bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.20;bump.inputs['Distance'].default_value=.018;l.new(tx.outputs['Color'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 else:
  tc=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=58.;noise.inputs['Detail'].default_value=3.;l.new(tc.outputs['Object'],noise.inputs['Vector'])
  bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.20;bump.inputs['Distance'].default_value=.012;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 if em is not None:bs.inputs['Emission Color'].default_value=(*em,1);bs.inputs['Emission Strength'].default_value=0.
 return m
brick=mat('red brick masonry',(.43,.133,.068));steel=mat('roof slate',(.16,.185,.19),.7);stone=mat('limestone',(.49,.44,.35));trim=mat('ornamental native CC0 detail',(.56,.51,.4),texture=True);glass=mat('deep bronze window glazing',(.07,.10,.115),.28,.35,(.91,.58,.22));windowstone=mat('rusticated native stone detail',(.43,.40,.34),texture=True);brickdetail=mat('native red brick detail',(.37,.11,.055),texture=True);dark=mat('recess shadow',(.10,.037,.025));frame=mat('window timber mullions',(.06,.045,.035),.62)
def mesh(name,vs,fs,ma,uv=None,smooth=False):
 me=bpy.data.meshes.new('868 '+name);me.from_pydata([vec(*v) for v in vs],[],fs);me.update()
 o=bpy.data.objects.new('868 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(ma)
 if uv:
  layer=me.uv_layers.new(name='Native')
  for poly in me.polygons:
   for li in poly.loop_indices:layer.data[li].uv=uv[me.loops[li].vertex_index]
 for poly in me.polygons:poly.use_smooth=smooth
 objects.append(o.name);return o
def box(name,e0,e1,t0,t1,y0,y1,ma):
 assert e1>e0 and t1>t0 and y1>y0,(name,e0,e1,t0,t1,y0,y1)
 vs=[(e,t,y) for y in [y0,y1] for e,t in [(e0,t0),(e1,t0),(e1,t1),(e0,t1)]]
 return mesh(name,vs,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],ma)
def photo_quad(name,e,t0,t1,y0,y1,ma,source):
 x0,yy0,x1,yy1=source
 uv=[(x0/1600,1-yy1/1067),(x1/1600,1-yy1/1067),(x1/1600,1-yy0/1067),(x0/1600,1-yy0/1067)]
 return mesh(name,[(e,t0,y0),(e,t1,y0),(e,t1,y1),(e,t0,y1)],[(0,1,2,3)],ma,uv)
def cylinder(name,e,t,base,top,r0,r1,ma,n=20):
 vs=[(e+rad*math.cos(2*math.pi*i/n),t+rad*math.sin(2*math.pi*i/n),y) for y,rad in [(base,r0),(top,r1)] for i in range(n)]
 return mesh(name,vs,[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],ma,smooth=True)
# Main footprint, front of veranda lies 1.25m east of measured recessed windows.
lo,hi=u(265),u(1335);lower=-3.40;front=1.27;rear=-10.0
# Structural backing, side returns, lower stone base with separate arch surfaces.
box('main masonry backing',rear,-.08,lo,hi,lower,h(214),brick)
box('stone lower floor full depth',rear,front,lo,hi,lower,h(660),stone)
photo_quad('native stone front unobscured upper belt',front+.01,lo,hi,h(700),h(660),windowstone,(280,660,1320,697))
# Native stone blocks at lower floor; choose clean repeated stone sections and separately create apertures.
for j in range(18):
 a=lo+(hi-lo)*j/18;b=lo+(hi-lo)*(j+1)/18
 photo_quad('native lower rustication block '+str(j),front+.009,a,b,lower,h(700),windowstone,(510,711,592,811))
# Window aperture geometry with solid arched glazing and radial rim.
def arch(name,e,t,y0,y1,w,ma,glaz=glass,trimwidth=.10):
 rad=w*.5;spring=y1-rad
 pts=[(t-rad,y0),(t+rad,y0),(t+rad,spring)]+[(t+rad*math.cos(a),spring+rad*math.sin(a)) for a in np.linspace(0,math.pi,21)[1:]]
 mesh(name+' arched glass',[(e+.015,x,y) for x,y in pts],[tuple(range(len(pts)))],glaz)
 # outer brick/stone arch ring and straight jambs, physical 5 cm relief
 outer=rad+trimwidth;V=[];F=[]
 for rr in [rad,outer]:
  for a in np.linspace(0,math.pi,25):V.append((e+.045,t+rr*math.cos(a),spring+rr*math.sin(a)))
 for i in range(24):F.append((i,i+1,i+26,i+25))
 mesh(name+' radial arch',V,F,ma)
 for side in [-1,1]:
  q=t+side*(rad+trimwidth/2);box(name+' jamb '+str(side),e,e+.065,q-trimwidth/2,q+trimwidth/2,y0,spring,ma)
 box(name+' central mullion',e+.02,e+.075,t-.026,t+.026,y0,y1-.06,frame)
 for f in [.28,.55,.76]:
  y=y0+(spring-y0)*f;box(name+' crossbar '+str(f),e+.02,e+.075,t-rad,t+rad,y-.025,y+.025,frame)
 # fanlight bars
 for a in np.linspace(.25,math.pi-.25,5):
  V=[(e+.065,t-.017,spring),(e+.065,t+.017,spring),(e+.065,t+rad*math.cos(a)+.014,spring+rad*math.sin(a)),(e+.065,t+rad*math.cos(a)-.014,spring+rad*math.sin(a))]
  mesh(name+' fan '+str(a),V,[(0,1,2,3)],frame)
# Ground arches and portal derived from actual visible front.
for i,(x,w) in enumerate([(390,140),(630,106),(975,106),(1200,140)]):
 arch('ground '+str(i),front+.012,u(x),lower+.15,h(705),w*scale,stone,trimwidth=.14)
box('entry stone portal',front,front+.17,u(704),u(892),lower,h(700),stone)
arch('central entry',front+.18,u(798),lower+.06,h(708),2.20,stone,trimwidth=.17)
photo_quad('portal native horizontal cap',front+.185,u(704),u(892),h(703),h(655),trim,(758,651,950,703))
# Two full-depth open balconies, paired round slender columns in each bay.
for lev,(yb,yt) in enumerate([(655,468),(432,280)]):
 floor=h(yb);top=h(yt)
 box(f'balcony slab {lev}',-.16,front+.12,lo-.07,hi+.07,floor-.19,floor+.05,stone)
 box(f'balcony coping {lev}',front-.08,front+.18,lo-.09,hi+.09,floor+.55,floor+.66,stone)
 for i,x in enumerate([300,515,1085,1295]):
  w=42*scale;box(f'brick pier {lev} {i}',-.05,front,u(x)-w/2,u(x)+w/2,floor+.04,top,brick)
  photo_quad(f'brick pier native face {lev} {i}',front+.012,u(x)-w/2,u(x)+w/2,floor+.11,top-.05,brickdetail,(1047,315,1081,381))
 for i,x in enumerate([480,566,714,731,874,903,1033,1248]):
  t=u(x);rr=.14
  cylinder(f'column shaft {lev} {i}',front-.04,t,floor+.52,top-.26,rr,rr*.84,stone)
  cylinder(f'column bottom molding {lev} {i}',front-.04,t,floor+.42,floor+.55,rr*1.27,rr*1.04,stone)
  cylinder(f'column capital {lev} {i}',front-.04,t,top-.27,top-.12,rr*.94,rr*1.43,stone)
  box(f'column cap block {lev} {i}',front-.26,front+.18,t-.22,t+.22,top-.12,top,stone)
 for i,x in enumerate([390,465,630,800,970,1140,1200]):
  # actual seven arched recessed windows, plane measured from left/right.
  arch(f'recessed level {lev} window {i}',-.045,u(x),floor+.32,top-.68,1.08,brick,trimwidth=.08)
 for i in range(57):
  t=lo+.36+(hi-lo-.72)*i/56
  if min(abs(t-u(x)) for x in [300,515,1085,1295])<.55:continue
  cylinder(f'baluster {lev} {i} base',front+.05,t,floor+.05,floor+.16,.085,.10,stone,12)
  cylinder(f'baluster {lev} {i} waist',front+.05,t,floor+.16,floor+.43,.10,.058,stone,12)
  cylinder(f'baluster {lev} {i} neck',front+.05,t,floor+.43,floor+.55,.058,.09,stone,12)
 # actual stone fascia between the two tiers
 if lev==0:
  box('mid entablature solid',-.14,front+.16,lo-.08,hi+.08,top,top+.50,stone)
  photo_quad('native middle entablature',front+.171,lo,hi,top,top+.50,trim,(272,421,1318,468))
# Upper front frieze with high resolution CC0 botanical relief.
f0,f1=h(280),h(214)
box('upper continuous entablature',-.5,front+.19,lo-.16,hi+.16,f0,f1,stone)
photo_quad('native upper continuous ornament',front+.202,lo,hi,f0,f1,trim,(270,217,1322,276))
# Actual dual pediments: solid triangular prism plus native relief textured triangle.
for j,(a,b,x,source) in enumerate([(265,565,415,[(248,208),(556,209),(395,110)]),(1045,1335,1183,[(1039,211),(1328,221),(1165,122)])]):
 t0,t1,tc=u(a),u(b),u(x);yb=h(214);yt=h(134)
 V=[(e,t,y) for e in [front-.35,front+.23] for t,y in [(t0,yb),(t1,yb),(tc,yt)]]
 mesh(f'gable solid pediment {j}',V,[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)],stone)
 uv=[(x/1600,1-y/1067) for x,y in source]
 mesh(f'gable native relief {j}',[(front+.241,t0,yb),(front+.241,t1,yb),(front+.241,tc,yt)],[(0,1,2)],trim,uv)
# Roof solid hips, behind portico; inferred roof extents from oblique references.
V=[(rear,lo,h(230)),(front-.35,lo,h(230)),(front-.35,hi,h(230)),(rear,hi,h(230)),(rear*.55,lo+2.2,h(165)),(rear*.55,hi-2.2,h(165))]
mesh('inferred hipped slate roof',V,[(0,1,4),(1,2,5,4),(2,3,5),(3,0,4,5),(0,3,2,1)],steel)
# Additional westward red side wing evident in the 2025 source.
box('inferred south projecting sidewing',rear,-.10,lo-3.15,lo,lower,h(253),brick)
box('sidewing cornice',rear-.10,.08,lo-3.3,lo, h(284),h(247),stone)
for yb,yt in [(655,468),(432,280),(850,675)]:
 arch('sidewing front arch '+str(yb),-.08,lo-1.35,max(lower+.18,h(yb)+.2),h(yt)-.25,1.12,brick)
# Candidate must not affect walking corridor.
rep={'identity':'China Merchants Building, No.9, OSM 178408820','scaleMPerNominalPhotoPx':scale,'recessedPlaneCenterXZ':C.tolist(),'frontOffsetM':front,'oldObjects':oldbounds,'newObjectCount':len(objects),'widthM':hi-lo,'heightM':h(134)-lower,'twoStoreysOpenVerandas':True,'materials':'CC0 Suicasmo native ornament stone brick crops; 2013 CC BY-SA 4.0 reference geometry only','limits':'Two lower window anchors independently validated; architectural heights from near frontal source ratios, depth/roof/side wing approximate. No whole-photo validation yet.'}
(d/'scene-868-public.json').write_text(json.dumps(rep,indent=2));print('868',len(objects),rep['widthM'],rep['heightM'],flush=True)
