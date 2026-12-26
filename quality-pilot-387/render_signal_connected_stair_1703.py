"""Physically connected visual stair trial anchored to corroborated stripe
and nose lines; inferred supporting sides. No navigation/collision update.
Source65 is entire photo reserve. No ferry access or invented connection.
"""
import bpy,bmesh,json,math,time,numpy as np
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-stair-coherent-1703';D=J/'signal-east-bank-rail-extension-candidate';s=bpy.context.scene;cam=s.camera
d=json.load(open(O/'stair-fit-1703-public.json'));ts=d['topWarningStripe'];gg=d['connectedGuardFit'];ll=d['lowerNosings'];P=np.array(ts['farObservedXYZ']);Q=np.array(ts['nearObservedXYZ']);axis=np.array(gg['axis']);side=(Q-P)/np.linalg.norm(Q-P);side[1]=0;side/=np.linalg.norm(side);y=ts['Y'];run=ll['runM'];rise=ll['riserM'];stop=gg['commonEndM'];start=-3*run-.45;W=np.linalg.norm(Q-P)
def B(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(v):return np.array([float(v[0]),float(v[2]),-float(v[1])])
def q(t,b,h):v=P+axis*t+side*b;v[1]=h;return v
def mat(name,col,rough,metal=0):
 m=bpy.data.materials.new('1703 '+name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*col,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal;return m
mstone=bpy.data.materials.get('1637 pale gray stone slabs') or mat('pale stone',(.43,.44,.43),.8)
mwall=bpy.data.materials.get('1651 inferred retaining wall pale granite') or mat('retaining stone',(.35,.36,.35),.88)
mstep=mat('dark slightly weathered stair nosing',(.26,.265,.26),.81);mrail=mat('charcoal observed powder coated guard',(.045,.049,.057),.4,.58);mrod=mat('slender dark metal infill',(.105,.11,.112),.43,.7)
myel=mat('yellow tactile warning segments',(.79,.68,.12),.64);mblk=mat('charcoal warning segments',(.075,.077,.074),.71)
mats=[mstone,mwall,mstep,mrail,mrod,myel,mblk]
V=[];F=[];M=[]
def face(vv,f,matid):k=len(V);V.extend([tuple(B(a))for a in vv]);F.extend([tuple(k+x for x in q)for q in f]);M.extend([matid]*len(f))
def cuboid(a,b,c,e,top,bottom,topmat=0,sideMat=1):
 v=[np.array([p[0],z,p[2]])for z in [bottom,top]for p in [a,b,c,e]]
 k=len(V);V.extend([tuple(B(x))for x in v]);F.extend([(k+4,k+5,k+6,k+7),(k,k+3,k+2,k+1),(k,k+1,k+5,k+4),(k+1,k+2,k+6,k+5),(k+2,k+3,k+7,k+6),(k+3,k,k+4,k+7)]);M.extend([topmat,sideMat,sideMat,sideMat,sideMat,sideMat])
def beam(a,b,height,width,matid):
 a=np.asarray(a);b=np.asarray(b);d=b-a;L=np.linalg.norm(d)
 if L<1e-5:return
 d/=L;n=np.cross(d,[0,1,0])
 if np.linalg.norm(n)<1e-5:n=np.array([1.,0.,0.])
 else:n/=np.linalg.norm(n)
 v=np.cross(n,d);vv=[p+sign*n*width*.5+sign2*v*height*.5 for p in [a,b]for sign,sign2 in [(-1,-1),(1,-1),(1,1),(-1,1)]];face(vv,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],matid)
# Measured stair nosings, actual three risers. Top landing anchored to stripe,
# no claim exact surrounding out-of-bay terrain. Full platform volume is
# visually inferred supporting construction, not an invented route.
pieces=[(0.,stop,y),( -run,0.,y-rise),(-2*run,-run,y-2*rise),(-3*run-.45,-2*run,y-3*rise)]
for a,b,h in pieces:
 cuboid(q(a,0,h),q(b,0,h),q(b,W,h),q(a,W,h),h,h-.21,0,1)
# Place actual contrasting warning strip on topmost edge; authored pattern,
# 0.085m breadth based on visual evidence, no surveyed dimensions.
seg=.135
for i,a in enumerate(np.arange(.04,W-.04,seg)):
 b=min(W-.04,a+seg);h=y+.003
 cuboid(q(.025,a,h),q(.115,a,h),q(.115,b,h),q(.025,b,h),h,h-.004,5 if i%2==0 else 6,5 if i%2==0 else 6)
# Raised granite side walls beneath the visible platform, inferred backing
# to existing modeled terrain; avoid unsupported far-side walkway extension.
# Backing limited to measured local footprint, not an assertion of real wall depth.
for a,b,h in pieces:
 for j in [0,W]:
  bb=j+.075 if j==0 else j-.075
  bot=-6.18 if j==0 else min(h-.14,-3.55)
  cuboid(q(a,j,h),q(b,j,h),q(b,bb,h),q(a,bb,h),h-.005,bot,1,1)
# Individual step edge faces emphasize physical shadows and solid noses.
for i in range(3):
 tt=-i*run;up=y-i*rise
 beam(q(tt,.025,up-.020),q(tt,W-.025,up-.020),.027,.020,2)
# Two source-constrained guard lines linked into slope down the steps. Preserve
# the published line-fit heights, fit near/far track offsets separately.
for sideName,A,top,far in [('far',np.array(gg['farAnchorXYZ']),gg['farTopY'],True),('near',np.array(gg['nearAnchorXYZ']),gg['nearTopY'],False)]:
 def R(t,h):p=A+axis*t;p[1]=h;return p
 # Upper horizontal and observed lower section; slope extends to lower landing.
 railLo=-1.60;lowtop=top-3*rise;end=stop
 # top rails + slim horizontal rods, with slope pieces.
 for t0,t1,h0,h1 in [(railLo,0.,lowtop,top),(0,end,top,top)]:
  beam(R(t0,h0),R(t1,h1),.062,.056,3)
  for off in np.linspace(.14,.55,6):beam(R(t0,h0-off),R(t1,h1-off),.012,.016,4)
 posts=[railLo,0,*np.linspace(1.46,end,5)]
 for t in posts:
  h=lowtop if t<0 else top;foot=y-3*rise if t<0 else y
  # source-fit near/far post base and coping, vertical construction.
  beam(R(t,foot+.045),R(t,h-.025),.062,.056,3)
  a=R(t-.10,foot);b=R(t+.1,foot);p1=a+side*.10;p2=b+side*.10;p3=b-side*.10;p4=a-side*.10
  cuboid(p1,p2,p3,p4,foot+.05,foot-.02,1,1)
 # far curb top approximate height, actual line fit, bounded upper segment.
 if far:
  a=R(0,y);b=R(end,y)
  cuboid(a-side*.065,b-side*.065,b+side*.115,a+side*.115,y+.15,y-.05,1,1)
mesh=bpy.data.meshes.new('1703 source-bounded stair and connected landing');mesh.from_pydata(V,[],F);mesh.update()
for m in mats:mesh.materials.append(m)
mesh.polygons.foreach_set('material_index',np.array(M,dtype=np.int32));uv=mesh.uv_layers.new(name='UVMap')
# Metric texture coordinates on all surfaces, preserving packed stone material.
arr=np.zeros((len(mesh.loops),2),dtype=np.float32)
for f0 in mesh.polygons:
 for ix in f0.loop_indices:
  v=np.array(mesh.vertices[mesh.loops[ix].vertex_index].co)
  arr[ix]=(v[0]/1.2,v[1]/1.2)if abs(f0.normal.z)>.6 else (v[0]/1.2,v[2]/1.2)
uv.data.foreach_set('uv',arr.ravel())
ob=bpy.data.objects.new(mesh.name,mesh);s.collection.objects.link(ob)
# Set up renderer and actual comparison cameras; baseline with untouched scene.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);fw=np.array(cfg['targetXYZ'])-c0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for o in s.objects:
 if o.type=='MESH' and not o.hide_render and o.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):o.hide_render=True
s.render.resolution_x=900;s.render.resolution_y=900;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0.
rep={'candidateTriangles':len(mesh.polygons),'sourceFit':d,'limits':'Source stripe and three nosings plus constrained terrace rails, width and tread spacing inferred visually. Supporting side walls to existing low terrain inferred and no route/nav changes. Selected CP835 remains untouched until testing.'}
rep['views']=[];ob.hide_render=True
def render(i,c,k):
 cam.location=B(c);cam.rotation_euler=(B(c+fw)-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 pts=[world_to_camera_view(s,cam,Vector(v))for v in V];zz=np.array([(x.x,1-x.y)for x in pts if x.z>0])
 roi=[float(np.clip(zz[:,0].min()-.025,0,1)),float(np.clip(zz[:,1].min()-.025,0,1)),float(np.clip(zz[:,0].max()+.025,0,1)),float(np.clip(zz[:,1].max()+.025,0,1))]if len(zz)else None
 s.render.filepath=str(O/(i+'-'+k+'-preview.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':i,'variant':k,'seconds':time.time()-t,'roi':roi});(O/'stair-actual-render-public.json').write_text(json.dumps(rep,indent=2))
for i in [65,68]:render('source'+str(i),C[i],'baseline')
# Scope exact old deck faces to the local observed footprint. Bmesh cuts
# plane intersections before deleting only the inside part, not full faces.
# Old lower land is left in place to support newly authored wall.
# Polygon is convex (slightly skewed by common rail axis).
corn=np.array([q(start,-.10,y),q(stop,-.10,y),q(stop,W+.10,y),q(start,W+.10,y)])[:,[0,2]]
# consistent inward perpendiculars
cen=corn.mean(0);planes=[]
for a,b in zip(corn,np.roll(corn,-1,axis=0)):
 v=b-a;n=np.array([-v[1],v[0]])/np.linalg.norm(v)
 if (cen-a)@n<0:n=-n
 planes.append((a,n))
def cut(o,materialIDs,ys):
 me=o.data;bm=bmesh.new();bm.from_mesh(me)
 for p0,n in planes:
  co=o.matrix_world.inverted()@B([p0[0],0,p0[1]]);no=o.matrix_world.to_3x3().transposed()@Vector((float(n[0]),-float(n[1]),0))
  bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.00005,plane_co=co,plane_no=no,clear_inner=False,clear_outer=False)
 drop=[]
 for f0 in bm.faces:
  v=local(o.matrix_world@f0.calc_center_median());xz=v[[0,2]]
  if ys[0]<v[1]<ys[1] and (materialIDs is None or f0.material_index in materialIDs) and all((xz-p0)@n>=-.0001 for p0,n in planes):drop.append(f0)
 n=len(drop);bmesh.ops.delete(bm,geom=drop,context='FACES_ONLY');bm.to_mesh(me);bm.free();me.update();return n
rep['oldUpperDeckRemovedFaces']=cut(bpy.data.objects['1656 upper path scoped to fitted landward edge'],None,(-3.7,-1.6))
rep['oldGuardRemovedFaces']=cut(bpy.data.objects['1651 retaining edges and inferred non-notch guard'],(1,2),(-3.6,-.6))
ob.hide_render=False;bpy.context.view_layer.update()
# Raycast each tread and upper floor. If old overlapping mesh is still first
# hit, report rather than treating the patch as walkable.
dg=bpy.context.evaluated_depsgraph_get();rays=[]
for a,b,h in pieces:
 for t in np.linspace(a+.03,b-.03,5):
  for v in np.linspace(.15,W-.15,5):
   p=q(t,v,h+.15);hit,co,norm,ix,o,_=s.ray_cast(dg,B(p),Vector((0,0,-1)),distance=.7)
   rays.append({'station':float(t),'expectedY':float(h),'actualY':float(co.z)if hit else None,'candidateHit':bool(hit and o==ob),'object':o.name if hit else None})
rep['supportAudit']=rays
# pack candidate with all original framing material data (offscreen hides are
# restored; they were render-only memory optimization).
for o in s.objects:
 if o.type=='MESH' and o.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):o.hide_render=False
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-connected-stair-1703.blend'))
for o in s.objects:
 if o.type=='MESH' and o.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):o.hide_render=True
for i in [65,68]:render('source'+str(i),C[i],'candidate')
render('walk',c0,'candidate')
