"""Build the previously absent actual roadside wall with real rectified
logo and luminous header on supported physical 3D geometry. Observed wall
radiance separate from physically inferred missing faces and inset glass."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));S=json.load(open(O/'stairwell-actual-display-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];B=json.load(open(O/'stairwell-display-wall-atlas-bounds-private.json'))
p=np.array(D['planeOrigin']);U=np.array(D['horizontalAxis']);N=np.array(D['frontNormal']);u0,u1=D['leftU'],D['rightU'];yl,yr=D['leftTop'],D['rightTop'];yb=D['groundCandidate'];ol,orr=D['openingLeftU'],D['openingRightU'];ot=D['openingTop'];ob=D['openingBottomCandidate'];th=D['thicknessInferredM'];s=bpy.context.scene;cam=s.camera
def w(v):return Vector((v[0],-v[2],v[1]))
def at(u,y,d=0):
 q=p+U*u+N*d;q[1]=y;return q
def top(u):return yl+(yr-yl)*(u-u0)/(u1-u0)
new=[]
# Existing model physical support audit at exact wall feet. Do not silently
# claim lower plaza collision if the original scene floor isn't present.
deps=bpy.context.evaluated_depsgraph_get();ground=[]
for u in np.linspace(u0+.1,u1-.1,8):
 x=w(at(u,yb+4,.38));dr=Vector((0,0,-1));hits=[]
 for k in range(24):
  h,loc,n,ii,o,m=s.ray_cast(deps,x,dr,distance=8)
  if not h:break
  if n.z>.65 and abs(loc.z-yb)<3:hits.append((float(loc.z),o.name))
  x=loc+dr*.01
 ground.append({'u':float(u),'groundHits':hits})
print('DISPLAY FOOT GROUND',ground,flush=True)
def phys(name,col,rough=.8,metal=0.,em=None,strength=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 if em is not None:bs.inputs['Emission Color'].default_value=(*em,1);bs.inputs['Emission Strength'].default_value=strength
 return m
fallback=phys('1980 inferred matching gray retaining stone',(.26,.25,.225),.85);cap=phys('1980 stone coping inferred pale',(.39,.38,.35),.77);black=phys('1980 dark anodized cabinet frame',(.035,.043,.048),.56,.55);glass=phys('1980 inferred blue glass recess',(.025,.12,.24),.29,.1,(.018,.10,.32),.55)
# Physical grain shader for unobserved wall, source-specific horizontal
# courses approximate 0.28–0.30m from observed stone texture.
def stone_nodes(m):
 n=m.node_tree.nodes;L=m.node_tree.links;bs=n.get('Principled BSDF');pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');L.new(pos.outputs['Position'],sep.inputs[0]);q=n.new('ShaderNodeMath');q.operation='DIVIDE';L.new(sep.outputs['Z'],q.inputs[0]);q.inputs[1].default_value=.284;fr=n.new('ShaderNodeMath');fr.operation='FRACT';L.new(q.outputs[0],fr.inputs[0]);d=n.new('ShaderNodeMath');d.operation='LESS_THAN';L.new(fr.outputs[0],d.inputs[0]);d.inputs[1].default_value=.025
 mix=n.new('ShaderNodeMixRGB');L.new(d.outputs[0],mix.inputs[0]);mix.inputs[1].default_value=(.26,.25,.225,1);mix.inputs[2].default_value=(.17,.165,.15,1);L.new(mix.outputs[0],bs.inputs['Base Color'])
 noise=n.new('ShaderNodeTexNoise');L.new(pos.outputs['Position'],noise.inputs['Vector']);noise.inputs['Scale'].default_value=28.;noise.inputs['Detail'].default_value=4.;bump=n.new('ShaderNodeBump');L.new(noise.outputs['Fac'],bump.inputs['Height']);bump.inputs['Distance'].default_value=.005;bump.inputs['Strength'].default_value=.35
 sub=n.new('ShaderNodeMath');sub.operation='SUBTRACT';sub.inputs[0].default_value=1.;L.new(d.outputs[0],sub.inputs[1]);join=n.new('ShaderNodeBump');L.new(sub.outputs[0],join.inputs['Height']);L.new(bump.outputs['Normal'],join.inputs['Normal']);join.inputs['Distance'].default_value=.004;join.inputs['Strength'].default_value=.4;L.new(join.outputs['Normal'],bs.inputs['Normal'])
stone_nodes(fallback)
front=fallback.copy();front.name='1980 direct observed three-view wall radiance and inferred stone';n=front.node_tree.nodes;L=front.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(O/'stairwell-display-wall-observed-native-private.png'));t.extension='CLIP';em=n.new('ShaderNodeEmission');L.new(t.outputs['Color'],em.inputs['Color']);mx=n.new('ShaderNodeMixShader');L.new(t.outputs['Alpha'],mx.inputs[0]);L.new(bs.outputs[0],mx.inputs[1]);L.new(em.outputs[0],mx.inputs[2]);L.new(mx.outputs[0],out.inputs['Surface'])
def emit_texture(name,img,strength):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links;t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(O/img));t.extension='EXTEND';e=n.new('ShaderNodeEmission');e.inputs['Strength'].default_value=strength;L.new(t.outputs['Color'],e.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(e.outputs[0],out.inputs['Surface']);return m
def mesh(name,V,F,materials,MI=None,UV=None):
 me=bpy.data.meshes.new(name);me.from_pydata([w(v)for v in V],[],F);me.update();o=bpy.data.objects.new(name,me);s.collection.objects.link(o)
 for m in materials:me.materials.append(m)
 if MI is not None:
  for q,k in zip(me.polygons,MI):q.material_index=int(k)
 if UV is not None:
  uv=me.uv_layers.new(name='Fixed source face UV');ix=np.array([l.vertex_index for l in me.loops],np.int32);uv.data.foreach_set('uv',np.array(UV,np.float32)[ix].ravel())
 new.append(o);return o
def atlas_uv(v):return ((np.dot(v-p,U)-B['u0'])/(B['u1']-B['u0']),(v[1]-B['y0'])/(B['y1']-B['y0']))
def block(name,a,b,loA,loB,hiA,hiB,depth=th,matfront=front):
 P=[at(a,loA),at(b,loB),at(b,hiB),at(a,hiA),at(a,loA,-depth),at(b,loB,-depth),at(b,hiB,-depth),at(a,hiA,-depth)]
 # Actual front direction confirmed by source rays, reverse front winding
 # if necessary using world cross to enable physically correct normals.
 face=[0,1,2,3]
 if np.dot(np.cross(P[1]-P[0],P[2]-P[0]),N)<0:face=face[::-1]
 Fs=[face,tuple(reversed([i+4 for i in face])),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
 return mesh(name,P,Fs,[matfront,fallback,cap],[0,1,1,1,2,1],[atlas_uv(v)for v in P])
# Exact panel-support plane. Four solid masonry pieces surround a genuine
# recessed rectangular opening, not a painted black rectangle.
block('1980 measured roadside display wall left',u0,ol,yb,yb,top(u0),top(ol))
block('1980 measured roadside display wall right',orr,u1,yb,yb,top(orr),top(u1))
block('1980 measured roadside display lintel',ol,orr,ot,ot,top(ol),top(orr))
block('1980 inferred lower inset sill',ol,orr,yb,yb,ob,ob)
# Physical cap continuous along measured top line, with modeled thickness.
Pc=[at(u0-.035,top(u0)-.035,.035),at(u1+.035,top(u1)-.035,.035),at(u1+.035,top(u1)+.016,.055),at(u0-.035,top(u0)+.016,.055),at(u0-.035,top(u0)-.035,-th-.06),at(u1+.035,top(u1)-.035,-th-.06),at(u1+.035,top(u1)+.016,-th-.06),at(u0-.035,top(u0)+.016,-th-.06)]
mesh('1980 continuous measured-slope stone cap',Pc,[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)],[cap])
def rect(name,a,b,lo,hi,depth,material):
 P=[at(a,hi,depth),at(b,hi,depth),at(b,lo,depth),at(a,lo,depth)]
 return mesh(name,P,[(0,3,2,1)],[material],UV=[(0,1),(1,1),(1,0),(0,0)])
# Inferred recessed dark aluminum/glass service front, not a fake photo of
# people. Actual source only directly textures the separate white/blue plates.
shadow=phys('1980 dark interior inferred',(.011,.016,.021),.92)
rect('1980 actual inset approximate back wall',ol,orr,ob,ot,-th-.025,shadow)
for a,b in [(ol+.06,(ol+orr)/2-.03),((ol+orr)/2+.03,orr-.06)]:
 rect('1980 inferred blue glass cabinet panel',a,b,ob+.12,ot-.12,-.19,glass)
rect('1980 real inset dark top casing',ol+.025,orr-.025,ot-.15,ot-.025,-.06,black)
rect('1980 dark bottom casing',ol+.02,orr-.02,ob+.02,ob+.12,-.06,black)
rect('1980 narrow central frame',((ol+orr)/2)-.035,((ol+orr)/2)+.035,ob,ot,-.075,black)
for key,q in S.items():
 P=np.array(q['worldCorners']);m=emit_texture('1980 actual native '+key,f'stairwell-actual-{key}-native-private.png',1.)
 # Independent directly fitted source planes, exact placement, frame depth
 # sits physically on new common front plane rather than floating.
 M=mesh('1980 actual rectified '+key,P,[(0,3,2,1)],[m],UV=[(0,1),(1,1),(1,0),(0,0)])
 cx=P.mean(0);up=np.array([0,1,0]);dx=q['widthM']/2+.016;dy=q['heightM']/2+.016;frontDepth=np.dot(cx-p,N)-.012
 pts=[cx+U*x+up*y-N*d for d in [.012,.085]for y in [-dy,dy]for x in [-dx,dx]]
 mesh('1980 physical '+key+' panel housing',pts,[(0,1,3,2),(4,6,7,5),(0,4,5,1),(1,5,7,3),(3,7,6,2),(2,6,4,0)],[black])
# No added dusk lamp intensity yet. Actual blue panel is luminous. Night
# localized illumination strength is a separate source-informed trial.
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
PV=np.array([at(u,y)for u in [u0,u1]for y in [yb,top(u)]])
rep={'limits':'Measured real panel/face and actual corroborated wall color, previously absent physical structure. Unobserved material fields, inset depth and lower service glass inferred. Separate whole-photo source reserve tests. Eye-height validation separate.','objects':len(new),'groundRayAudit':ground,'views':[]}
for i in [64,66]:
 cam.location=w(C[i]);co=(PV-C[i])@A.T;xy=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;lo=np.maximum(np.floor(xy.min(0)-30).astype(int),0);hi=np.minimum(np.ceil(xy.max(0)+30).astype(int),[900,600]);x,y=lo;X,Y=hi
 s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600;bpy.context.view_layer.update()
 s.render.filepath=str(O/f'stairwell-display-wall-reserve{i}-candidate-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'crop':list(map(int,[x,y,X,Y])),'seconds':time.time()-t})
# One actual full physical frame, show context without cropping.
cam.location=w(C[66]);s.render.use_border=s.render.use_crop_to_border=False;bpy.context.view_layer.update();s.render.filepath=str(O/'local-scene-reserve66-display-wall-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['fullViewSeconds']=time.time()-t
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/'stairwell-display-wall-render-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-roadside-display-wall-1980-trial.blend'))
