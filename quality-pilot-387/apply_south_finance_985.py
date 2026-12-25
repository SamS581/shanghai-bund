"""Source-grounded physical crown/body candidate for the southern mapped
finance tower. Measured front corners, bulb and silhouette profile;
sides/rear, scalloped decoration, window grid and alternate lighting
inferred. Only front photo atlas selected as a candidate; right atlas
is grazing-angle blurred and deliberately rejected. Actual overlap check
prevents inserting a duplicate building."""
import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/south-finance-981';r=json.load(open(p/'crown-profile-983-public.json'));a=json.load(open(p/'facade-984-public.json'))
m=json.load(open(p.parent/'longitudinal-map-979/association-979-public.json'));ob=next(q for q in m['rows'] if q['id']==1156865543);assert ob['strictMappedAssociation']
A=np.array(r['frontAxisXZ']);B=np.array(r['inwardAxisXZ']);L=np.array(r['frontLeftWorldM'])[[0,2]];R=np.array(r['frontRightWorldM'])[[0,2]];width=r['frontWidthM'];depth=r['inferredDepthM'];C=np.array(r['crownCenterXZ']);body=r['bodyRoofY'];bulb=r['bulbY']
footprint=np.array(ob['footprintXZ']);ids=[]
# Real scene overlap check, not packed name scan. Only individual building-
# sized nonhidden objects can trigger rejection; large terrain/city meshes
# not accepted as proof of absence or a reason to duplicate.
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render:continue
 bb=np.array([o.matrix_world@Vector(v) for v in o.bound_box])
 if np.ptp(bb[:,2])<25:continue
 P=np.c_[bb[:,0],-bb[:,1]];span=np.ptp(P,axis=0);center=P.mean(0)
 if span[0]*span[1]>6500:continue
 k=center-R;e=k@A;t=k@B
 if -.8<=e<=width+.8 and -.8<=t<=depth+.8 and bb[:,2].max()>45:ids.append({'object':o.name,'heightM':float(bb[:,2].max()),'centerXZ':center.tolist()})
(p/'overlap-985-public.json').write_text(json.dumps({'overlapConflicts':ids,'candidateOSM':1156865543,'limits':'Scene bounds of nonhidden individual tall objects; need actual render to verify no duplication against large city surface layers.'},indent=2))
assert not ids,('Possible existing geometry overlap, not adding duplicate',ids)
assert bpy.data.objects.get('solid building 1156865543') is None
def world(xz,y):return (float(xz[0]),float(-xz[1]),float(y))
mats={}
def material(name,color,rough,metal=0.,em=0.):
 m=bpy.data.materials.new('985 '+name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if em:
  b.inputs['Emission Color'].default_value=(.82,.70,.50,1);s=n.new('ShaderNodeValue');s.name='985 dusk-inferred light';s['weight']=em;l.new(s.outputs[0],b.inputs['Emission Strength'])
 mats[name]=m;return m
stone=material('warm grey stone body',(.34,.33,.30),.74);glass=material('window glazing',(.13,.17,.18),.36,.22);lit=material('sparse inferred occupied windows',(.25,.24,.21),.37,.18,.25);trim=material('light stone bands',(.42,.42,.39),.58);roof=material('grey blue crown glazing',(.24,.33,.35),.32,.26);metal=material('scalloped pale metal',(.39,.41,.39),.42,.4)
# Fixed front atlas. No use of side atlas (grazing angle distortion).
front=material('front source atlas',(.34,.33,.30),.65)
n=front.node_tree.nodes;l=front.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');uv=n.new('ShaderNodeTexCoord')
im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(p/'front-native-984-rgba.png'),check_existing=True);im.extension='CLIP';l.new(uv.outputs['UV'],im.inputs['Vector'])
mask=n.new('ShaderNodeTexImage');mask.image=bpy.data.images.load(str(p/'front-dusk-light-mask-984.png'),check_existing=True);mask.image.colorspace_settings.name='Non-Color';l.new(uv.outputs['UV'],mask.inputs['Vector'])
day=n.new('ShaderNodeValue');day.name='985 front day transfer';dusk=n.new('ShaderNodeValue');dusk.name='985 front captured dusk';night=n.new('ShaderNodeValue');night.name='985 front inferred night'
def mul(a,b):
 q=n.new('ShaderNodeMath');q.operation='MULTIPLY'
 for i,v in enumerate([a,b]):
  if isinstance(v,(float,int)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
mix=n.new('ShaderNodeMixRGB');mix.blend_type='MIX';l.new(mul(im.outputs['Alpha'],day.outputs[0]),mix.inputs[0]);mix.inputs[1].default_value=(.34,.33,.30,1);l.new(im.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],bs.inputs['Base Color'])
l.new(im.outputs['Color'],bs.inputs['Emission Color']);l.new(mul(mul(mask.outputs['Color'],night.outputs[0]),.75),bs.inputs['Emission Strength'])
em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs['Color']);sh=n.new('ShaderNodeMixShader');l.new(mul(im.outputs['Alpha'],dusk.outputs[0]),sh.inputs[0]);l.new(bs.outputs[0],sh.inputs[1]);l.new(em.outputs[0],sh.inputs[2]);l.new(sh.outputs[0],out.inputs['Surface'])
V={};F={};UV={}
def poly(ma,pts,uvs=None):
 key=ma.name;v=V.setdefault(key,[]);f=F.setdefault(key,[]);u=UV.setdefault(key,[]);k=len(v);v.extend(pts);f.append(tuple(range(k,k+len(pts))));u.extend(uvs or [(0,0)]*len(pts))
def wall(ma,a,b,y0,y1):poly(ma,[world(a,y0),world(b,y0),world(b,y1),world(a,y1)],[(0,0),(1,0),(1,1),(0,1)])
P=[R,L,L+depth*B,R+depth*B]
for i,a0 in enumerate(P):
 b=P[(i+1)%4];wall(front if i==0 else stone,a0,b,-3.4,body)
 # Subtle physical window relief on three unseen/side facades. Do not overlay
 # photographed front; keep front direct visible where source support exists.
 if i==0:continue
 e=b-a0;N=max(2,int(np.linalg.norm(e)/2.9))
 out0=np.array([e[1],-e[0]])/np.linalg.norm(e)*.04
 if ((a0+b)/2-C)@out0<0:out0=-out0
 for j,y in enumerate(np.arange(1,body-2,3.5)):
  for k in range(N):
   aa=a0+e*(k+.18)/N+out0;bb=a0+e*(k+.79)/N+out0;wall(lit if (i*13+j*7+k*11)%17==0 else glass,aa,bb,y,y+2.0)
  wall(trim,a0+out0,b+out0,y-.16,y+.02)
poly(stone,[world(x,body) for x in P])
# Crown superellipse contour from corroborated source chords. Height profile
# is fixed in world meters; decorative band geometry is physically modeled.
prof=[(body,r['profile'][0]['radius'])]+[(q['y'],q['radius']) for q in r['profile']]+[(bulb-.5,.8),(bulb+.5,.55)]
ang=np.linspace(0,2*np.pi,64,endpoint=False);ca=np.sign(np.cos(ang))*np.abs(np.cos(ang))**.66;sa=np.sign(np.sin(ang))*np.abs(np.sin(ang))**.66
def ring(y,rad):
 pts=C+rad*(ca[:,None]*A+sa[:,None]*B);return [world(x,y) for x in pts]
for i in range(len(prof)-1):
 a0=ring(*prof[i]);b0=ring(*prof[i+1])
 for k in range(64):poly(roof,[a0[k],a0[(k+1)%64],b0[(k+1)%64],b0[k]])
# Mesh trim belts separate from the glazing, plus scalloped arch ribs via curves.
for y in [116.,123.,130.,136.5,141.8,145.1]:
 rad=float(np.interp(y,[q[0] for q in prof],[q[1] for q in prof]));lo0=ring(y-.15,rad+.17);hi0=ring(y+.15,rad+.17)
 for k in range(64):poly(metal,[lo0[k],lo0[(k+1)%64],hi0[(k+1)%64],hi0[k]])
for key,v in V.items():
 me=bpy.data.meshes.new(key);me.from_pydata(v,[],F[key]);me.update();me.materials.append(bpy.data.materials[key]);uv0=me.uv_layers.new(name='UVMap')
 for k,uv2 in enumerate(UV[key]):uv0.data[k].uv=uv2
 o=bpy.data.objects.new(key,me);bpy.context.collection.objects.link(o);o['985 candidate']=True
# Scalloped vertical arch ribs across the four sides at each visible tier.
def curve(name,pts,rad=.11):
 cu=bpy.data.curves.new('985 '+name,'CURVE');cu.dimensions='3D';cu.bevel_depth=rad;cu.bevel_resolution=1;sp=cu.splines.new('POLY');sp.points.add(len(pts)-1)
 for p0,x in zip(sp.points,pts):p0.co=(*x,1)
 cu.materials.append(metal);o=bpy.data.objects.new('985 '+name,cu);bpy.context.collection.objects.link(o);o['985 candidate']=True
for j,(lo,hi) in enumerate(zip([115.5,122.8,129.8,136.3,141.6],[122.8,129.8,136.3,141.6,145.2])):
 mid=(lo+hi)/2;rad=float(np.interp(mid,[q[0] for q in prof],[q[1] for q in prof]));N=4 if j<2 else 3 if j<4 else 2
 for side in range(4):
  theta=side*np.pi/2
  for k in range(N):
   pts=[]
   for u in np.linspace(0,1,12):
    phi=theta+((k+u)/N-.5)*np.pi/2;y=lo+(hi-lo)*(.12+.72*math.sin(np.pi*u))
    rr=float(np.interp(y,[q[0] for q in prof],[q[1] for q in prof]))+.13
    c=math.copysign(abs(math.cos(phi))**.66,math.cos(phi));ss=math.copysign(abs(math.sin(phi))**.66,math.sin(phi));pts.append(world(C+rr*(c*A+ss*B),y))
   curve('crown scallop %d-%d-%d'%(j,side,k),pts,.12)
# Antenna inferred length from actual native appearance; bulb geo anchored.
bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,radius=.9,location=world(C,bulb));o=bpy.context.object;o.name='985 observed crown bulb';o.data.materials.append(metal);o['985 candidate']=True
bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=.15,depth=12,location=world(C,bulb+6.2));o=bpy.context.object;o.name='985 inferred thin roof antenna';o.data.materials.append(metal);o['985 candidate']=True
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 day.outputs[0].default_value=.65 if mode=='day' else 0.;dusk.outputs[0].default_value=.87 if mode=='dusk' else 0.;night.outputs[0].default_value=1. if mode=='night' else 0.
 for ma in mats.values():
  q=ma.node_tree.nodes.get('985 dusk-inferred light')
  if q:q.outputs[0].default_value=q['weight'] if mode=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
print('985 candidate body crown, front native only, physical mesh faces',sum(map(len,F.values())),flush=True)
