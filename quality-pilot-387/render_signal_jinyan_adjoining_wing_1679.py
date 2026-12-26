"""Build physical connecting wing behind roadside mature trees from measured
front eaves and gable/ridge landmarks. Side/rear depth and windows inferred,
source-facing upper construction cloth modeled as bounded textured geometry.
No route or interiors added. Physical surfaces available to native texture
projection after separate geometric verification."""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-jinyan-adjoining-wing-1679';s=bpy.context.scene
rep=json.load(open(O/'wing-outline-public.json'));P={k:np.array(v,dtype=float)for k,v in rep['triangulatedOutlineXYZ'].items()}
A=P['gable_left_eave'];B=P['gable_right_eave'];R=P['gable_ridge'];D=P['lower_wing_roof_right'];base=-5.58
t=(B-A)[[0,2]];length=np.linalg.norm(t);t/=length;n=np.array([-t[1],t[0]]);C65=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][65]
# Inward away from source camera (closed estimated mass).
if n@(C65[[0,2]]-A[[0,2]])>0:n=-n
depth=12.;rep['estimatedRearDepthM']=depth
V=[];F=[];M=[];mats=[]
def material(name,rgb,rough=.85):
 m=bpy.data.materials.new('1679 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;mats.append(m);return len(mats)-1
stone=material('warm historic ashlar',(.32,.27,.23));trim=material('limestone trim',(.41,.35,.28));cloth=material('gray observed scaffold fabric',(.34,.29,.25),.94);glass=material('dark historic recess',(.055,.067,.068),.28);roof=material('estimated rear roof',(.21,.2,.18),.9);frame=material('dark iron frame',(.085,.075,.062),.55)
for i in (stone,trim,cloth):
 b=mats[i].node_tree.nodes.get('Principled BSDF');nn=mats[i].node_tree.nodes;ll=mats[i].node_tree.links;g=nn.new('ShaderNodeNewGeometry');noise=nn.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=20 if i!=cloth else 75;noise.inputs['Detail'].default_value=2.;ll.new(g.outputs['Position'],noise.inputs[0]);bump=nn.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.018 if i!=cloth else .012;bump.inputs['Strength'].default_value=.22;ll.new(noise.outputs['Fac'],bump.inputs['Height']);ll.new(bump.outputs[0],b.inputs['Normal'])
def world(q):return [float(q[0]),-float(q[2]),float(q[1])]
def add(v,f,m):
 j=len(V);V.extend([world(q)for q in v]);F.extend([[j+k for k in q]for q in f]);M.extend([m]*len(f))
def pt(Q,t,h,d=0):
 return [float(Q[0]+n[0]*d),h,float(Q[2]+n[1]*d)]
def rect(P0,P1,y0,y1,d,m):
 add([pt(P0,t,y0,d),pt(P1,t,y0,d),pt(P1,t,y1,d),pt(P0,t,y1,d)],[(0,2,1),(0,3,2)],m)
# Lower stone frontage with explicitly inferred physically inset windows.
# Upper observed gray material represents the actual construction covering;
# the native photograph will later be mapped only to surface-supported parts.
def face_lower(A,B,top,covered):
 L=np.linalg.norm((B-A)[[0,2]]);t0=(B-A)/L
 def p0(x):return A+t0*x
 lower=12.1 if covered else top-.5;floorN=5 if covered else 6;dy=(lower-base)/floorN;bay=max(2,int(round(L/3.2)));w=L/bay
 for j in range(floorN):
  y0=base+j*dy;y1=y0+dy;lo=y0+dy*.22;hi=y0+dy*.80
  rect(A,B,y0,lo,0,stone);rect(A,B,hi,y1,0,stone)
  for k in range(bay):
   c=(k+.5)*w;ww=w*.66;x0=c-ww/2;x1=c+ww/2
   rect(p0(k*w),p0(x0),lo,hi,0,stone);rect(p0(x1),p0((k+1)*w),lo,hi,0,stone);rect(p0(x0),p0(x1),lo,hi,.15,glass)
   rect(p0(x0-.07),p0(x0),lo-.04,hi+.04,-.018,trim);rect(p0(x1),p0(x1+.07),lo-.04,hi+.04,-.018,trim)
   rect(p0(x0-.09),p0(x1+.09),lo-.11,lo,-.08,trim);rect(p0(x0-.09),p0(x1+.09),hi,hi+.12,-.08,trim);rect(p0(c-.035),p0(c+.035),lo,hi,.13,frame)
  rect(A,B,y1-.06,y1+.06,-.025,trim)
 if covered:
  # cloth profile anchored to measured eaves: bounded shallow irregular folds
  nx=max(12,int(L/.30));ny=max(7,int((top-lower)/.5));v=[]
  for y in np.linspace(lower,top,ny+1):
   for x in np.linspace(0,L,nx+1):
    q=p0(x);fold=-.065-.045*np.sin(x*2.7+y*.9)-.025*np.sin(x*7.3-y*1.4);v.append(pt(q,t,y,fold))
  f=[]
  for iy in range(ny):
   for ix in range(nx):
    k=iy*(nx+1)+ix;f += [(k,k+nx+2,k+1),(k,k+nx+1,k+nx+2)]
  add(v,f,cloth)
 rect(A,B,top-.19,top,-.12,trim)
# Measured gable eaves and ridge: source camera front outline retained.
eave=(A[1]+B[1])/2;face_lower(A,B,eave,True)
add([pt(A,t,A[1],-.05),pt(R,t,R[1],-.05),pt(B,t,B[1],-.05)],[(0,1,2)],cloth)
# End/rear shell and roof, inferred width/depth; measured front profile.
Ar=A.copy();Br=B.copy();Rr=R.copy()
for z in (Ar,Br,Rr):z[[0,2]]+=n*depth
add([pt(A,t,base),pt(Ar,t,base),Ar,A],[(0,1,2),(0,2,3)],stone);add([pt(B,t,base),pt(Br,t,base),Br,B],[(0,2,1),(0,3,2)],stone)
add([pt(Ar,t,base),pt(Br,t,base),Br,Ar],[(0,2,1),(0,3,2)],stone);add([A,R,Rr,Ar],[(0,1,2),(0,2,3)],roof);add([R,B,Br,Rr],[(0,1,2),(0,2,3)],roof);add([Ar,Rr,Br],[(0,2,1)],roof)
# Adjacent lower wing front roof end as approximate triangulated landmark,
# shares measured right gable location horizontally.
B0=B.copy();B0[1]=D[1];face_lower(B0,D,float(D[1]),False);Dr=D.copy();B0r=B0.copy();Dr[[0,2]]+=n*depth;B0r[[0,2]]+=n*depth
add([B0,D,Dr,B0r],[(0,1,2),(0,2,3)],roof);add([pt(D,t,base),pt(Dr,t,base),Dr,D],[(0,2,1),(0,3,2)],stone);add([pt(B0r,t,base),pt(Dr,t,base),Dr,B0r],[(0,2,1),(0,3,2)],stone)
me=bpy.data.meshes.new('1679 measured connecting gable and inferred rear shell');me.from_pydata(V,[],F);me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',np.array(M,dtype='i4'));ob=bpy.data.objects.new('1679 source constrained adjoining gable wing',me);s.collection.objects.link(ob)
rep.update({'physicalWingTriangles':len(F),'physicalWingVertices':len(V),'measuredGableFront':True,'estimatedSideRearRoof':True,'underlyingExistingSceneUnchanged':True,'views':[]});(O/'wing-render-public.json').write_text(json.dumps(rep,indent=2))
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.]);cam=s.camera
def W(q):return Vector(world(q))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for label,c in [('source65',C[65]),('source62',C[62]),('source70',C[70]),('walk',c0)]:
 cam.location=W(c);cam.rotation_euler=(W(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-wing.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':label,'seconds':time.time()-st});(O/'wing-render-public.json').write_text(json.dumps(rep,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-jinyan-wing-1679.blend'))
