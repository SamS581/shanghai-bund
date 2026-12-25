"""Reconstruct measured octagonal upper HSBC drum with fixed photo-textured
faces, real stone relief pilasters, cornices and modeled balcony balusters.
Replace only old warped drum/upper shoulder, retain measured dome/finial,
lower architecture. Source radiance calibrated only from training imagery."""
import bpy,bmesh,numpy as np,math,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-drum-native-641';r=json.load(open(p/'hsbc-dome-619/drum-corner-fit-640-private.json'));T=np.array(r['topCornersWorldM']);B0=np.array(r['bottomCornersWorldM']);cx,cz=r['centerXZ'];top=r['topY'];bot=r['bottomY'];radius=(r['topCircumradiusM']+r['bottomCircumradiusM'])/2;phase=math.radians(r['cornerPhaseDeg']);roof=json.load(open(p/'hsbc-dome-native-622/bake-report-private.json'))['geometry'];trim=roof['trimBaseY']
def B(v):return (float(v[0]),float(-v[2]),float(v[1]))
def image(n,pth):
 q=n.new('ShaderNodeTexImage');q.image=bpy.data.images.load(str(pth),check_existing=True);q.image.pack();q.extension='EXTEND';return q
def material(name,face=None,color=(.22,.19,.16,1),dark=False):
 ma=bpy.data.materials.new('643 '+name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=color;bs.inputs['Roughness'].default_value=.79;bs.inputs['Specular IOR Level'].default_value=.19
 noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=48.;noise.inputs['Detail'].default_value=3.;tex=n.new('ShaderNodeTexCoord');l.new(tex.outputs['Object'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.10;bump.inputs['Distance'].default_value=.012;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 night=n.new('ShaderNodeValue');night.name='643 night stone wash';night.outputs[0].default_value=0.;l.new(night.outputs[0],bs.inputs['Emission Strength']);bs.inputs['Emission Color'].default_value=(.22,.14,.075,1) if not dark else (.07,.045,.025,1)
 day=n.new('ShaderNodeValue');day.name='643 true day drum';day.outputs[0].default_value=0.;du=n.new('ShaderNodeValue');du.name='643 calibrated dusk drum';du.outputs[0].default_value=0.
 source=d/f'face-{face}-clean-albedo.png' if face is not None else None
 def layer(base,col,alpha,toggle,strength):
  mat=n.new('ShaderNodeEmission');l.new(col,mat.inputs[0]);m=n.new('ShaderNodeMath');m.operation='MULTIPLY';l.new(toggle.outputs[0],m.inputs[0]);l.new(alpha,m.inputs[1]);g=n.new('ShaderNodeMath');g.operation='MULTIPLY';l.new(m.outputs[0],g.inputs[0]);g.inputs[1].default_value=strength;mix=n.new('ShaderNodeMixShader');l.new(g.outputs[0],mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(mat.outputs[0],mix.inputs[2]);return mix.outputs[0]
 if source is not None and source.exists():
  Al=image(n,source);D=image(n,d/f'face-{face}-calibrated-dusk.png');mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=color;l.new(Al.outputs['Alpha'],mix.inputs[0]);l.new(Al.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],bs.inputs['Base Color'])
  a=layer(bs.outputs[0],Al.outputs['Color'],Al.outputs['Alpha'],day,.30);a=layer(a,D.outputs['Color'],D.outputs['Alpha'],du,.82);l.new(a,out.inputs['Surface'])
 else:
  # Real average training stone appearance, not fitted to reserved photos.
  s=np.array([.435,.400,.388])*(.65 if dark else 1.);lin=[float(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4) for v in s]
  em=n.new('ShaderNodeEmission');em.inputs[0].default_value=(*lin,1);m=n.new('ShaderNodeMath');m.operation='MULTIPLY';l.new(du.outputs[0],m.inputs[0]);m.inputs[1].default_value=.78;mix=n.new('ShaderNodeMixShader');l.new(m.outputs[0],mix.inputs[0]);l.new(bs.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 return ma
stone=material('cornice limestone');dark=material('window recess',color=(.06,.055,.047,1),dark=True);R=[]
def mesh(name,V,F,U,mat,smooth=False):
 me=bpy.data.meshes.new(name);me.from_pydata([B(v) for v in V],[],F);me.update();o=bpy.data.objects.new('landmark 178407325 part 643 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(mat);uv=me.uv_layers.new(name='Measured drum fixed UV')
 for f,coords in zip(me.polygons,U):
  f.use_smooth=smooth
  for j,k in zip(f.loop_indices,coords):uv.data[j].uv=k
 o.pass_index=6002;return o
# Remove warped upper drum band and its duplicate photo planes. Slice at
# fixed levels first, preserving lower facade and measured roof/finial.
removed=[]
for part in [3,6]:
 o=bpy.data.objects.get(f'landmark 178407325 part {part}')
 if not o or o.hide_render:continue
 M=o.matrix_world.copy();inv=M.inverted();bm=bmesh.new();bm.from_mesh(o.data)
 for v in bm.verts:v.co=M@v.co
 for z in [bot-.40,trim+.05]:
  bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=(0,0,z),plane_no=(0,0,1))
 bad=[]
 for f in bm.faces:
  V=np.array([v.co for v in f.verts]);c=V.mean(0)
  if bot-.40+.001<c[2]<trim+.05-.001 and np.linalg.norm(c[:2]-np.array([cx,-cz]))<12.3:bad.append(f)
 bmesh.ops.delete(bm,geom=bad,context='FACES')
 for v in bm.verts:v.co=inv@v.co
 bm.to_mesh(o.data);bm.free();o.data.update();removed.append({'part':part,'removedFaces':len(bad)})
# octagonal ring with physical steps and proper projecting cap.
def ring(name,profile,ma=stone):
 V=[];F=[];U=[]
 for y,rr in profile:
  for i in range(8):
   a=phase+i*np.pi/4;V.append([cx+rr*np.cos(a),y,cz+rr*np.sin(a)])
 for j in range(len(profile)-1):
  for i in range(8):
   k=(i+1)%8;F.append((j*8+i,(j+1)*8+i,(j+1)*8+k,j*8+k));U.append([(0,0),(0,1),(1,1),(1,0)])
 return mesh(name,V,F,U,ma)
ring('lower projecting bed cornice',[(bot-.40,radius+.25),(bot-.25,radius+.43),(bot-.10,radius+.30),(bot,radius+.02)])
for i in range(8):
 j=(i+1)%8;ma=material(f'actual fixed wall face {i}',i);mesh(f'measured flat wall face {i}',[B0[i],T[i],T[j],B0[j]],[(0,1,2,3)],[[(0,0),(0,1),(1,1),(1,0)]],ma)
# Upper masonry cornice and reduced shoulder behind measured dome.
ring('upper deep molded cornice',[(top,radius),(top+.18,radius+.24),(top+.37,radius+.45),(top+.57,radius+.43),(top+.73,radius+.18),(top+.95,radius+.13)])
ring('upper shoulder course',[(top+.95,radius+.10),(top+1.18,radius+.10),(top+1.34,radius-.12),(top+1.48,radius-.12),(top+1.64,radius-.30),(top+1.92,radius-.36),(top+2.10,radius-.55),(trim-.10,roof['radiusAtTrimM']+.35),(trim,roof['radiusAtTrimM']+.18)])
# Local physical oriented solid box and small turned balusters.
def box(name,c,n,t,depth,width,y0,y1,ma=stone,bevel=.02):
 C=np.array(c);C[1]=0;V=[]
 for y in [y0,y1]:
  for e,u in [(1,-1),(1,1),(-1,1),(-1,-1)]:V.append(C+n*e*depth/2+t*u*width/2+[0,y,0])
 F=[(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0),(4,7,6,5),(0,1,2,3)];U=[[(0,0),(0,1),(1,1),(1,0)]]*6
 o=mesh(name,V,F,U,ma)
 if bevel:b=o.modifiers.new('Stone eased edge','BEVEL');b.width=bevel;b.segments=2
 return o
for i in range(8):
 # Actual visible corner pilasters, measured joint positions, modeled 
 # stone relief radius and profile rather than a photo-facing overlay.
 a=phase+i*np.pi/4;n=np.array([np.cos(a),0,np.sin(a)]);t=np.array([-np.sin(a),0,np.cos(a)]);c=np.array([cx,0,cz])+n*(radius-.045)
 box(f'corner pilaster {i}',c,n,t,.37,.96,bot+.08,top-.14)
 box(f'pilaster foot {i}',c+n*.04,n,t,.48,1.12,bot+.02,bot+.23)
 box(f'pilaster capital {i}',c+n*.04,n,t,.48,1.12,top-.25,top+.03)
# Real balcony visible on photographed faces; modeled actual-like baluster
# relief aligned within center two-thirds, no distant floating fragments.
balustV=[];balustF=[];balustU=[]
def baluster(c,i):
 center=np.array(c);K=10;profile=[(bot+.27,.10),(bot+.37,.10),(bot+.45,.075),(bot+.58,.065),(bot+.74,.10),(bot+.90,.09),(bot+1.00,.12)]
 j0=len(balustV)
 for y,rr in profile:
  for k in range(K):
   a=2*np.pi*k/K;balustV.append([center[0]+rr*np.cos(a),y,center[2]+rr*np.sin(a)])
 for a in range(len(profile)-1):
  for k in range(K):
   l=(k+1)%K;balustF.append((j0+a*K+k,j0+(a+1)*K+k,j0+(a+1)*K+l,j0+a*K+l));balustU.append([(0,0),(0,1),(1,1),(1,0)])
for i in range(8):
 j=(i+1)%8;u0=B0[i].copy();u1=B0[j].copy();center=(u0+u1)/2;center[1]=0;t=u1-u0;t[1]=0;L=np.linalg.norm(t);t/=L;n=center-np.array([cx,0,cz]);n/=np.linalg.norm(n)
 # Upper roof real parapet tabs, low shallow modeled rectangular detail.
 box(f'upper roof parapet tab {i}',center-n*.22,n,t,.46,L*.32,top+1.75,top+2.50,bevel=.07)
 if i not in (0,1,5,6,7):continue
 c=center+n*.21;groups=[(-.34,-.10),(.10,.34)] if i==0 else [(-.33,.33)]
 for k,(u,v) in enumerate(groups):
  w=(v-u)*L;cc=c+t*(u+v)*.5*L
  box(f'balcony base {i}-{k}',cc,n,t,.49,w+.12,bot+.04,bot+.26)
  box(f'balcony handrail {i}-{k}',cc+n*.03,n,t,.30,w+.15,bot+1.00,bot+1.15)
  count=4 if i==0 else 9
  for a in np.linspace(u+.035,v-.035,count):baluster(c+t*a*L+n*.08,i)
 if i==0:box('observed center balcony podium',c+n*.05,n,t,.49,L*.19,bot+.12,bot+1.18)
mesh('solid stone balcony balusters',balustV,balustF,balustU,stone,True)
rep={'measuredOctagonCenterXZ':r['centerXZ'],'circumradiusM':[r['bottomCircumradiusM'],r['topCircumradiusM']],'measuredWallHeightM':top-bot,'medianLeaveOneCameraOutPx':r['medianLeaveOneCameraOutPx'],'removedOldFaces':removed,'actualDayFaces':5,'calibratedDuskFaces':5,'solidBalusterFaces':len(balustF),'limits':'Actual measured ring corner geometry, actual public daylight photography and clean training dusk calibration. Ornament dimensions inferred from photographic design, unobserved west faces generic. No independent render result yet.'};(d/'scene-report-643-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-643-hsbc-measured-drum-candidate.blend'))
