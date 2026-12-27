"""Actual offline near-field stairwall fixture trial. Four photographed signs/
vents supported by existing modeled wall, 44 mm measured grille pitch. All
geometry fixed in world coordinates, no invented legible text or floating decals.
"""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';s=bpy.context.scene;cam=s.camera
fixtures=json.load(open(O/'stairwall-rectified-fixtures-private.json'));support=json.load(open(O/'stairwall-supported-placement-public.json'));frames=json.load(open(O/'wall-reserve-camera-frames-private.json'))
n2=np.array(support['modelNormalXZ']);N=np.array([n2[0],0,n2[1]]);plane=support['modelPlaneOffset'];UP=np.array([0,1,0])
def w(p):return Vector((p[0],-p[2],p[1]))
def world(p):return tuple(w(p))
def mat(name,color,metal=0.,rough=.6):
 m=bpy.data.materials.new(name);m.use_nodes=True;m.diffuse_color=(*color,1);p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=rough;return m
dark=mat('1968 stairwell plaque and grille frame',(.024,.027,.029),.30,.60);silver=mat('1968 stairwell brushed aluminium louvers',(.55,.57,.59),.28,.45);sp=silver.node_tree.nodes.get('Principled BSDF');sp.inputs['Emission Color'].default_value=(.30,.32,.34,1);sp.inputs['Emission Strength'].default_value=.12
new=[];points=[];report=[]
def box(name,center,x,y,z,half,material):
 hx,hy,hz=half;coords=[center+sx*hx*x+sy*hy*y+sz*hz*z for sz in [-1,1]for sy in [-1,1]for sx in [-1,1]]
 me=bpy.data.meshes.new(name);me.from_pydata([world(p)for p in coords],[],[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]);me.update();o=bpy.data.objects.new(name,me);s.collection.objects.link(o);me.materials.append(material);new.append(o);return o
def plate(name,C,R,width,height,material,offset):
 P=np.array([C-R*width/2+UP*height/2,C+R*width/2+UP*height/2,C+R*width/2-UP*height/2,C-R*width/2-UP*height/2])+N*offset
 me=bpy.data.meshes.new(name);me.from_pydata([world(p)for p in P],[],[(0,1,2,3)]);me.update();uv=me.uv_layers.new(name='Actual rectified source');uv.data.foreach_set('uv',np.array([0,1,1,1,1,0,0,0],np.float32));o=bpy.data.objects.new(name,me);s.collection.objects.link(o);me.materials.append(material);new.append(o);return P
for name,q in fixtures.items():
 if not q['acceptedForTrial']:continue
 P=np.array(q['worldCorners']);C=P.mean(0);adj=plane-C[[0,2]]@n2;C=C+N*adj
 # use the actual model wall support, measured plaque extents and correctly facing rectangle
 R=(P[1]-P[0]+P[2]-P[3])/2;R[1]=0;R-=N*np.dot(R,N);R/=np.linalg.norm(R);W=q['widthMeters'];H=q['heightMeters'];prefix='1968 stairwell '+name
 m=mat(prefix+' actual photo material',(.2,.2,.2),.05,.62);n=m.node_tree.nodes;l=m.node_tree.links;tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/q['texture']));p=n.get('Principled BSDF');l.new(tex.outputs['Color'],p.inputs['Base Color'])
 # Captured dusk plaque/grille radiance, fixed to physical front face. No viewer-dependent projection.
 out=n.get('Material Output');em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=1.;l.new(em.outputs[0],out.inputs['Surface'])
 # Slight non-emissive photo detail from texture, actual base material still receives scene light.
 box(prefix+' thin supported backing',C+N*.011,R,UP,N,[W/2,H/2,.010],dark)
 verts=plate(prefix+' native visible face',C,R,W,H,m,.022);points.extend(verts)
 count=0
 if 'vent' in name:
  pitch=q['candidateLouverPitchMeters'];count=max(1,int((H-.05)/pitch));frame=.022
  # Physical fine metal frame and horizontal slat relief, directly measured pitch.
  for sign in [-1,1]:
   box(prefix+f' vertical frame {sign}',C+R*sign*(W/2-frame/2)+N*.031,R,UP,N,[frame/2,H/2,.014],dark)
   box(prefix+f' horizontal frame {sign}',C+UP*sign*(H/2-frame/2)+N*.031,R,UP,N,[W/2,frame/2,.014],dark)
  for k in range(count):
   h=(k-(count-1)/2)*pitch
   box(prefix+f' louver {k:02d}',C+UP*h+N*.031,R,UP,N,[(W-2*frame)/2,.0065,.010],silver)
 report.append({'fixture':name,'measuredWidthM':W,'measuredHeightM':H,'supportNormalShiftM':float(adj),'frontOffsetM':.022,'louverCount':count,'louverPitchM':q.get('candidateLouverPitchMeters')})
# Calibrated actual stone wall patch on the model support plane, just in front
# of physical wall. Native photographed color only in support mask, alpha fade.
D=np.load(O/'stairwall-native-stone-geometry-private.npz');Q=D['corners']+D['normal'][None,:]*.004
me=bpy.data.meshes.new('1968 fixed native stone wall patch');me.from_pydata([world(p)for p in Q],[],[(0,1,2,3)]);me.update()
uv=me.uv_layers.new(name='Native planar stone atlas');uv.data.foreach_set('uv',np.array([0,1,1,1,1,0,0,0],np.float32))
stone=bpy.data.objects.new('1968 supported native stairwall stone atlas',me);s.collection.objects.link(stone)
m=bpy.data.materials.new('1968 native observed dusk stone surface');m.use_nodes=True;n=m.node_tree.nodes;n.clear();l=m.node_tree.links
t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(O/'stairwall-native-stone-atlas-private.png'));em=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],em.inputs['Color']);tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(t.outputs['Alpha'],mx.inputs[0]);l.new(tr.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);out=n.new('ShaderNodeOutputMaterial');l.new(mx.outputs[0],out.inputs['Surface']);me.materials.append(m)
# Continue the actual observed stone height-gradient over the corresponding
# physical wall faces, allowing the native patch to feather into matched colour
# rather than standing out as a bright rectangular projection. Outside the
# observed patch this is inferred material, not reconstructed photo texture.
ob=bpy.data.objects['1742 source-constrained long recessed stair and guard']
ob.data=ob.data.copy();P=np.array([ob.matrix_world@v.co for v in ob.data.vertices])
source=np.array([[166,163,158],[164,161,156],[159,156,151],[148,147,145],[154,155,155],[143,143,143],[114,118,122],[111,116,121],[105,112,115],[91,99,102],[85,94,98],[77,86,89]],float)/255.
linear=np.where(source<=.04045,source/12.92,((source+.055)/1.055)**2.4)
mat0=bpy.data.materials.new('1969 dusk measured height-colour stone continuation');mat0.use_nodes=True
nodes=mat0.node_tree.nodes;nodes.clear();links=mat0.node_tree.links
geo=nodes.new('ShaderNodeNewGeometry');sep=nodes.new('ShaderNodeSeparateXYZ');links.new(geo.outputs['Position'],sep.inputs[0])
normalize=nodes.new('ShaderNodeMapRange');links.new(sep.outputs['Z'],normalize.inputs['Value']);normalize.inputs['From Min'].default_value=-5.53444289;normalize.inputs['From Max'].default_value=-3.18472254
ramp=nodes.new('ShaderNodeValToRGB');links.new(normalize.outputs['Result'],ramp.inputs[0])
for e in list(ramp.color_ramp.elements)[2:]:ramp.color_ramp.elements.remove(e)
ramp.color_ramp.elements[0].position=0;ramp.color_ramp.elements[0].color=(*linear[-1],1)
ramp.color_ramp.elements[1].position=1;ramp.color_ramp.elements[1].color=(*linear[0],1)
for i in range(12):
 e=ramp.color_ramp.elements.new(1-(i+.5)/12);e.color=(*linear[i],1)
noise=nodes.new('ShaderNodeTexNoise');links.new(geo.outputs['Position'],noise.inputs['Vector']);noise.inputs['Scale'].default_value=43;noise.inputs['Detail'].default_value=2
scale=nodes.new('ShaderNodeMapRange');links.new(noise.outputs['Fac'],scale.inputs['Value']);scale.inputs['To Min'].default_value=.92;scale.inputs['To Max'].default_value=1.08
mix=nodes.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=1;links.new(ramp.outputs['Color'],mix.inputs[1]);links.new(scale.outputs['Result'],mix.inputs[2])
em=nodes.new('ShaderNodeEmission');links.new(mix.outputs[0],em.inputs['Color']);out=nodes.new('ShaderNodeOutputMaterial');links.new(em.outputs[0],out.inputs['Surface'])
idx=len(ob.data.materials);ob.data.materials.append(mat0);face_stats=[]
for poly in ob.data.polygons:
 p=P[np.array(poly.vertices)];q=np.c_[p[:,0],p[:,2],-p[:,1]]
 if np.max(abs(q[:,[0,2]]@n2-plane))>.12:continue
 if np.ptp(q[:,1])<.25:continue
 v=np.array(ob.matrix_world.to_3x3()@poly.normal);n3=np.array([n2[0],-n2[1],0.])
 if abs(np.dot(v,n3))<.97:continue
 poly.material_index=idx;face_stats.append({'area':float(poly.area),'heightRange':[float(p[:,2].min()),float(p[:,2].max())]})
print('WALL CONTINUATION FACES',face_stats,flush=True)
assert face_stats
# Align the actual local wall crest and the existing continuous guard shape
# to two-view triangulated post feet and caps. No reserve-image fitting.
# This trial preserves topology. Source-ground continuity at both transition
# boundaries remains a visual gate before selection.
Dguard=np.load(O/'stairwall-guard-post-triangulated-private.npz')
F=Dguard['foot'];T=Dguard['top'];c=F[:5].mean(0);axis=np.mean(np.diff(F,axis=0),axis=0);axis[1]=0;axis/=np.linalg.norm(axis);nn=np.array([axis[2],0,-axis[0]])
uF=(F-c)@axis;uT=(T-c)@axis;uf0=float(uF.min());uf1=float(uF.max())
basefit=np.polyfit(uF[:5],F[:5,1],1);topfit=np.polyfit(uT,T[:,1],1)
sidefoot=np.polyfit(uF[:5],(F[:5]-c)@nn,1);sidetop=np.polyfit(uT,(T-c)@nn,1)
P0=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);mapP=P0[:,[0,2,1]].copy();mapP[:,2]*=-1
uu=(mapP-c)@axis;dd=(mapP-c)@nn
# Only the current local wall strip. Infer the original crest upper edge
# from existing pale wall quads, whose tops are the actual support for guards.
guardmat={i for i,m in enumerate(ob.data.materials) if m and m.name=='1742 dark iron upper guards'}
guardids=set();wallids=set();crest=[]
for poly in ob.data.polygons:
 ids=np.array(poly.vertices);a=mapP[ids];mean=a.mean(0);u=(mean-c)@axis;d=(mean-c)@nn
 mname=ob.data.materials[poly.material_index].name
 if poly.material_index in guardmat:guardids.update(ids.tolist())
 elif (mname in ('1742 darker lower wall band','1742 pale weathered masonry top wall','1969 dusk measured height-colour stone continuation')):
  wallids.update(ids.tolist())
  if abs(d)<.55 and uf0-1.7<u<uf1+1.7 and a[:,1].max()>-3.15 and np.ptp(a[:,1])>.35:
   crest.append([float(u),float(a[:,1].max())])
crest=np.array(crest);assert len(crest)>10
# Upper envelope in bins rejects lower wall-band seams. Original wall
# curvature is preserved in a dense interpolation, not one global slope.
bins=np.linspace(uf0-1.7,uf1+1.7,35);old=[]
for a,b in zip(bins[:-1],bins[1:]):
 q=crest[(crest[:,0]>=a)&(crest[:,0]<b),1]
 if len(q):old.append(((a+b)/2,float(np.quantile(q,.85))))
old=np.array(old);assert len(old)>15
print('GUARD OLD CREST',old.tolist(),flush=True)
oldbase=np.interp(uu,old[:,0],old[:,1]);newbase=np.polyval(basefit,uu);newtop=np.polyval(topfit,uu)
# 1.3 m along-edge transition, local strip no unrelated opposite rail.
fade=np.clip(np.minimum((uu-uf0+1.3)/1.3,(uf1+1.3-uu)/1.3),0,1);fade=fade*fade*(3-2*fade)
fade*=np.clip((.72-abs(dd))/.22,0,1)
newP=mapP.copy();gcnt=0;wcnt=0
for i in sorted(guardids|wallids):
 if fade[i]<=0:continue
 z=mapP[i,1];h=z-oldbase[i]
 if i in guardids:
  # Old guard nominal 1.05 m high; use actual foot and top profile.
  frac=np.clip(h/1.05,-.08,1.1);newZ=newbase[i]+frac*(newtop[i]-newbase[i])
  newP[i,1]+=fade[i]*(newZ-z)
  # Match lean magnitude, preserve tube thickness and old relative cross-section.
  targetSide=(1-np.clip(frac,0,1))*np.polyval(sidefoot,uu[i])+np.clip(frac,0,1)*np.polyval(sidetop,uu[i])
  newP[i]+=nn*fade[i]*(targetSide+.17)
  gcnt+=1
 elif z>oldbase[i]-1.4 and z<oldbase[i]+.18:
  alpha=np.clip((z-oldbase[i]+1.4)/1.4,0,1)
  newP[i,1]+=fade[i]*alpha*(newbase[i]-oldbase[i]);wcnt+=1
# Convert corrected map points back to original mesh coordinates.
inv=ob.matrix_world.inverted()
for i in np.where(np.linalg.norm(newP-mapP,axis=1)>1e-5)[0]:
 ob.data.vertices[int(i)].co=inv@w(newP[int(i)])
ob.data.update()
guardreport={'guardVertices':gcnt,'wallVertices':wcnt,'oldCrestRange':old[:,1].tolist(),'newFootProfile':basefit.tolist(),'newTopProfile':topfit.tolist(),'maxDisplacementM':float(np.linalg.norm(newP-mapP,axis=1).max()),'alongCoreM':[uf0,uf1],'transitionM':1.3}
print('GUARD TRIAL',guardreport,flush=True)
assert gcnt>100 and wcnt>15
assert len(report)==4
points=np.array(points);S=s
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Actual same-camera combined native stone and supported fixture trial, fitted wall-supported photo details only. Door/plaque excluded as imprecise. Physical louvers approximate metal profiles, measured pitch. Inferred height-dependent continuation matches the observed wall beyond the native patch. No production save.','objects':report,'inferredContinuationFaces':face_stats,'guardGeometry':guardreport,'views':[]}
for i in [64,66,70]:
 q=frames[str(i)];C0=np.array(q['C']);target=np.array(q['target']);A=np.array(q['frame']);cam.location=w(C0);cam.rotation_euler=(w(target)-cam.location).to_track_quat('-Z','Y').to_euler()
 cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*q['F']/q['W'];s.render.resolution_x=q['W'];s.render.resolution_y=q['H'];s.render.resolution_percentage=50;s.render.use_border=True;s.render.use_crop_to_border=True
 # predeclared crop bounds from all fixed world fixture corners; margin 90 px at 900x600.
 v=(points-C0)@A.T;pix=(v[:,:2]/v[:,2,None]*q['F']+[q['W']/2,q['H']/2])*.5;lo=np.maximum(np.floor(pix.min(0)-90).astype(int),0);hi=np.minimum(np.ceil(pix.max(0)+90).astype(int),[900,600]);x0,y0=lo;x1,y1=hi
 assert x1-x0>=100 and y1-y0>=100
 s.render.border_min_x=x0/900;s.render.border_max_x=x1/900;s.render.border_min_y=1-y1/600;s.render.border_max_y=1-y0/600
 for variant in ['registered-crest-guard']:
  if variant=='stone' and i!=64:continue
  for ob in new:ob.hide_render=variant=='stone'
  stone.hide_render=False
  bpy.context.view_layer.update();s.render.filepath=str(O/f'stairwall-reserve{i}-{variant}-private.png');now=time.time();bpy.ops.render.render(write_still=True)
  rep['views'].append({'row':i,'variant':variant,'crop':[int(x0),int(y0),int(x1),int(y1)],'seconds':time.time()-now});(O/'stairwall-registered-crest-guard-render-public.json').write_text(json.dumps(rep,indent=2))
