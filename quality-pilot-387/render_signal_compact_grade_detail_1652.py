"""Repair verified mapped-terrain occlusion in compact west cell and
restore metric paving joint detail under source color. Same geometry
apart from localized inferred terrain backing. No claim of measured
road grade, independent photographic quality, or complete scene."""
import bpy,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-compact-grade-detail-actual-1652';O.mkdir(exist_ok=True);s=bpy.context.scene
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
ob=bpy.data.objects['1651 mapped city terrain with local inferred grade'];old=ob.data;mats=list(old.materials)
A=np.load(J/'signal-plaza-paving-bands-candidate/continuous-plaza-geometry-v1-private.npz');Q=A['V'][A['F'][::30]].mean(1)
def ray_report():
 bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();out=[]
 for x,y,z in Q:
  h,pt,no,i,b,_=s.ray_cast(dg,world([x,y+2,z]),Vector((0,0,-1)),distance=2.5)
  out.append({'firstHit':b.name if h else None,'heightDeltaM':float(pt.z-y)if h else None})
 return out
before=ray_report()
# The original grade radial transform interpolated from distant vertex
# positions. Split each actual triangle along a fixed neighborhood
# rectangle; inside, keep the 2D map class with its inferred local Y.
# Outside, retain the original interpolated surface. No terrain above
# source-backed lower paving within this explicit region.
rect=[(0,112.,1),(0,228.,-1),(1,-604.,1),(1,-470.,-1)] # Blender X,Y horizontal
def clip(v,axis,c,sign):
 out=[]
 if len(v)<3:return out
 for i,a in enumerate(v):
  b=v[(i+1)%len(v)];da=(a[axis]-c)*sign;db=(b[axis]-c)*sign;ia=da>=-1e-8;ib=db>=-1e-8
  if ia:out.append(a)
  if ia!=ib:out.append(a+(b-a)*(da/(da-db)))
 return out
V=[];F=[];M=[];split=0;insideFaces=0;insideArea=0.
def triangle(poly,mid,inner):
 global insideFaces,insideArea
 if len(poly)<3:return
 for k in range(1,len(poly)-1):
  v=np.array([poly[0],poly[k],poly[k+1]]);area=np.linalg.norm(np.cross(v[1]-v[0],v[2]-v[0]))/2
  if area<1e-8:continue
  if inner:
   oldv=v.copy();v[:,2]=[-6.47,-5.56,-6.46,-6.43,-6.42][mid];insideFaces+=1;insideArea+=abs(np.cross(oldv[1]-oldv[0],oldv[2]-oldv[0])[2])/2
  j=len(V);V.extend(v);F.append([j,j+1,j+2]);M.append(mid)
for f0 in old.polygons:
 poly=[np.array(ob.matrix_world@old.vertices[i].co)for i in f0.vertices];mid=f0.material_index
 if mid==1:triangle(poly,mid,False);continue
 b0=np.array(poly)
 if b0[:,0].max()<112 or b0[:,0].min()>228 or b0[:,1].max()<-604 or b0[:,1].min()>-470:triangle(poly,mid,False);continue
 rem=poly;outer=[]
 for axis,c,sg in rect:
  ext=clip(rem,axis,c,-sg)
  if len(ext)>=3:outer.append(ext)
  rem=clip(rem,axis,c,sg)
  if len(rem)<3:break
 if len(rem)>=3:
  split+=1
  for q in outer:triangle(q,mid,False)
  triangle(rem,mid,True)
 else:triangle(poly,mid,False)
me=bpy.data.meshes.new('1652 locally split map backing, actual map classes');me.from_pydata(V,[],F);me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',np.array(M,'i4'));ob.data=me;ob.name='1652 locally split mapped terrain'
# Upper pavement: source atlas provides broad scene-specific color, never
# stretched as the only visible texture. Metric physical repeat for
# visible stone joints and grain. Dusk color detail is intentionally
# inferred, not new observed grout. Preserve prior UV location.
def mn(n,l,op,a,b=None):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if x is None:continue
  if isinstance(x,(float,int,np.number)):q.inputs[i].default_value=float(x)
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
deck=bpy.data.objects['1651 contiguous upper path and exact notch'];mat=deck.data.materials[0];n=mat.node_tree.nodes;l=mat.node_tree.links;bs=n.get('Principled BSDF');tx=next(x for x in n if x.type=='TEX_IMAGE');em=next(x for x in n if x.type=='EMISSION');uv=n.new('ShaderNodeTexCoord');sp=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sp.inputs[0]);u=mn(n,l,'MULTIPLY',sp.outputs['X'],16.0);v=mn(n,l,'MULTIPLY',sp.outputs['Y'],337.6521)
# Source image shows staggered, rectangular granite slabs. Use metric
# .60 x 1.15 m blocks and a small 8 mm joint, not a repeated fake photo.
row=mn(n,l,'FLOOR',mn(n,l,'DIVIDE',v,1.15));phase=mn(n,l,'MULTIPLY',mn(n,l,'MODULO',row,2.),.30)
du=mn(n,l,'MODULO',mn(n,l,'ADD',u,phase),.60);dv=mn(n,l,'MODULO',v,1.15)
d=mn(n,l,'MINIMUM',mn(n,l,'MINIMUM',du,mn(n,l,'SUBTRACT',.60,du)),mn(n,l,'MINIMUM',dv,mn(n,l,'SUBTRACT',1.15,dv)))
joint=mn(n,l,'LESS_THAN',d,.0055)
geo=n.new('ShaderNodeNewGeometry');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=53.;noise.inputs['Detail'].default_value=3.;l.new(geo.outputs['Position'],noise.inputs[0])
block=n.new('ShaderNodeTexWhiteNoise');combine=n.new('ShaderNodeCombineXYZ');l.new(mn(n,l,'FLOOR',mn(n,l,'DIVIDE',mn(n,l,'ADD',u,phase),.60)),combine.inputs[0]);l.new(row,combine.inputs[1]);l.new(combine.outputs[0],block.inputs['Vector'])
# Bound contrast; source retains band color and broad photographic stains.
gain=mn(n,l,'MULTIPLY',mn(n,l,'ADD',.90,mn(n,l,'MULTIPLY',block.outputs['Value'],.20)),mn(n,l,'MULTIPLY',mn(n,l,'ADD',.89,mn(n,l,'MULTIPLY',noise.outputs['Fac'],.22)),mn(n,l,'SUBTRACT',1.,mn(n,l,'MULTIPLY',joint,.46))))
mx=n.new('ShaderNodeMixRGB');mx.blend_type='MULTIPLY';mx.inputs[0].default_value=1.;l.new(tx.outputs['Color'],mx.inputs[1]);l.new(gain,mx.inputs[2]);l.new(mx.outputs[0],em.inputs[0]);l.new(mx.outputs[0],bs.inputs['Base Color'])
bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.007;bump.inputs['Strength'].default_value=.46;l.new(mn(n,l,'SUBTRACT',noise.outputs['Fac'],mn(n,l,'MULTIPLY',joint,.9)),bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
# Lower plaza: multiply supported source colors by restrained normalized
# physical stone detail. Avoid changing source alpha, UV, or evidence.
lower=bpy.data.objects['1637 continuous paving bands candidate'];lowerMod=[]
for m in lower.data.materials:
 n=m.node_tree.nodes;l=m.node_tree.links;em=next(x for x in n if x.type=='EMISSION');images=[x for x in n if x.type=='TEX_IMAGE'];src=next(x for x in images if 'plaza-observed' in x.image.name);phys=next(x for x in images if 'basecolor' in x.image.name)
 # Normalize to authored material median in scene-linear space.
 med=.20 if 'setts' in phys.image.name else .42
 scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';l.new(phys.outputs['Color'],scale.inputs[0]);scale.inputs['Scale'].default_value=1/med
 m0=n.new('ShaderNodeMixRGB');m0.blend_type='MULTIPLY';m0.inputs[0].default_value=.7;l.new(src.outputs['Color'],m0.inputs[1]);l.new(scale.outputs['Vector'],m0.inputs[2]);l.new(m0.outputs[0],em.inputs[0]);lowerMod.append(m.name)
after=ray_report()
# Actual matched source views and same translated normal-eye height.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];g=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');rows=g['V'].reshape(len(g['stations']),len(g['lateral']),3);sta=g['stations'];q=np.array([np.interp(245,sta,rows[:,16,k])for k in range(3)]);q[1]+=.035
cases={'source65-context':(C[65],np.array([191.,-5.5,546.8]),850),'source62-context':(C[62],np.array([191.5,-4.1,518.]),720),'upper-eye-245':(q+[0,1.65,0],q+[-20,-1.,6],750)}
# Exact raw reserve pose: whole photograph 87 and 92 were not used in
# texture fitting. Geometry/pose mismatch may confound pixel metrics.
R=json.load(open(J/'camera-registration-1505/journey-registered-poses-1505-private.json'))
for i in (87,92):
 c=np.array(R[i]['candidateCameraLocalM']);t=np.array([191.,-5.5,546.8])if i==87 else np.array([191.5,-4.1,518.]);cases[f'reserve{i}']=(c,t,850 if i==87 else 720)
rep={'inferredBackingScopeXZ':[112,228,470,604],'splitOriginalTriangles':split,'newInnerFaces':insideFaces,'innerPlanAreaM2':insideArea,'actualFloorRaysBefore':before,'actualFloorRaysAfter':after,'lowerDetailMaterials':lowerMod,'upperMetricSlabDimsM':[.60,1.15],'limits':'Only local inferred grade backing, not new measured road grade. Upper and lower stone joints and noise physical authored detail, source broad colors unchanged. Reserve camera raw pose not independently refined and may affect comparisons. No whole-scene lifelike claim.','views':[]}
(O/'grade-detail-public.json').write_text(json.dumps(rep,indent=2));cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';s.cycles.samples=16;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.render.resolution_x=1080;s.render.resolution_y=720
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['source65-context','source62-context','upper-eye-245']
for k in keys:
 c,t,ff=cases[k];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*ff/1080;s.render.filepath=str(O/(k+'.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'id':k,'camera':c.tolist(),'seconds':time.time()-st});(O/'grade-detail-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-grade-detail-1652.blend'))
