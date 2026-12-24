"""Refine full-scene physically based baseline: native façade resolution, coherent lighting,
mapped road and pedestrian context, curved illuminated installation anchored in training views.
Replacement vehicles are generic authored models. No heldout calibration or texture fitting."""
import bpy,math,random,json,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
ROOT=Path.cwd();REPO=ROOT/'bund-progress';AS=ROOT/'release382/Full-scene';OUT=ROOT/'quality-pilot-387';M=json.load(open(AS/'scene-manifest.json'));rng=random.Random(827)
def B(p):return (float(p[0]),float(-p[2]),float(p[1]))
def mesh(name,P,F,m,UV=None,col=None):
 a=bpy.data.meshes.new(name);a.from_pydata([B(x) for x in P],[],F);a.update();o=bpy.data.objects.new(name,a);(col or bpy.context.collection).objects.link(o);a.materials.append(m)
 if UV is not None:
  l=a.uv_layers.new(name='UVMap')
  for i in a.loops:l.data[i.index].uv=UV[i.vertex_index]
 return o
def mat(name,color,rough=.65,metal=0,em=None):
 m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal
 if em:p.inputs['Emission Color'].default_value=(*em[0],1);p.inputs['Emission Strength'].default_value=em[1]
 return m
def strip(name,lo,hi,left,right,y,m,repeat=3,zstep=1.5):
 P=[];F=[];UV=[]
 for z in np.linspace(lo,hi,int((hi-lo)/zstep)+2):
  for x in [left(z),right(z)]:P.append((x,y(x,z),z));UV.append((x/repeat,z/repeat))
  if len(P)>2:k=len(P)-4;F.append((k,k+2,k+3,k+1))
 return mesh(name,P,F,m,UV)
def gy(x,z):
 a,b,c=M['pavement']['planeYXZ'];y=a*x+b*z+c
 for band in M['pavement']['planeBands']:
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];t=max(0,min(1,(z-l)/(h-l)));t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
path=sorted([(q[2],q[0]) for q in M['splat']['routePointsM']]);wn=sorted(M['westBorder']['nodes'],key=lambda q:q['zM']);pr=json.load(open(REPO/'data/promenade-osm.json'))['rows']
def interp(a,z):return float(np.interp(z,[q[0] for q in a],[q[1] for q in a]))
def cx(z):return interp(path,z)
def wx(z):return cx(z)+interp([(q['zM'],q['smoothOffsetM']) for q in wn],z)
def floor(x,z):return gy(wx(z),z)-interp([(q['zM'],q['smoothDropM']) for q in wn],z)-.16
def road(z,k):return float(np.interp(z,[q[0] for q in pr],[q[k] for q in pr]))
# Update only the underlying textures, no change to UVs or source crop.
replacements=[]
for i in bpy.data.images:
 name=Path(bpy.path.abspath(i.filepath)).name;src=OUT/'assets/native-facades'/name
 if src.is_file() and name in ['hsbc-facade.webp','hsbc-crown.webp','customs-facade.webp']:
  i.filepath=str(src);i.reload();replacements.append(name)
assert len(replacements)==3,replacements
# Differing physical illumination and visible environment: do not tone-map an LDR sky twice.
s=bpy.context.scene;n=s.world.node_tree.nodes;l=s.world.node_tree.links;env=next(x for x in n if x.type=='TEX_ENVIRONMENT');old=next(x for x in n if x.type=='BACKGROUND');out=next(x for x in n if x.type=='OUTPUT_WORLD')
old.inputs['Strength'].default_value=2.3;old.name='World illumination';cam=n.new('ShaderNodeBackground');cam.name='Camera sky radiance';cam.inputs['Strength'].default_value=1.;l.new(env.outputs[0],cam.inputs[0]);lp=n.new('ShaderNodeLightPath');mix=n.new('ShaderNodeMixShader');l.new(lp.outputs['Is Camera Ray'],mix.inputs[0]);l.new(old.outputs[0],mix.inputs[1]);l.new(cam.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs[0])
s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=0;s.view_settings.gamma=1.0
for o in bpy.data.objects:
 if o.type=='LIGHT' and o.data.type=='SUN':o.data.energy=.08
# road and pedestrian surfaces share a common elevation, physical roughness, separate geometry.
sidewalk=bpy.data.materials['PBR granite tiles'].copy();sidewalk.name='lower plaza paving PBR';roadmat=bpy.data.materials['PBR roadway'].copy();roadmat.name='road asphalt material';p=roadmat.node_tree.nodes.get('Principled BSDF');p.inputs['Roughness'].default_value=.78
for o in bpy.data.objects:
 if o.name.startswith('continuous solid lower street context'):
  o.data.materials.clear();o.data.materials.append(sidewalk)
strip('mapped road west/east carriageways',-330,460,lambda z:road(z,5)-5,lambda z:road(z,6)+5,lambda x,z:floor(x,z)+.055,roadmat,3)
mark=mat('painted road lane markings',(.65,.65,.58),.7)
for z in range(100,351,6):
 for key,offset in [(5,-1.6),(5,1.6),(6,-1.6),(6,1.6)]:
  def lane(t):return road(t,key)+offset
  strip('road lane dash',z,z+3,lambda t:lane(t)-.055,lambda t:lane(t)+.055,lambda x,t:floor(x,t)+.065,mark,1,1.5)
for key,ofs in [(5,-4.4),(6,4.4)]:
 strip('road edge white stripe',100,350,lambda z:road(z,key)+ofs-.07,lambda z:road(z,key)+ofs+.07,lambda x,z:floor(x,z)+.065,mark,1,3)
# generic traffic solids, 3D shaped rather than projected moving people/cars
def car_shell(name,sections,m,col):
 P=[];F=[];N=16
 for j,(z,w,lo,hi) in enumerate(sections):
  for i in range(N):
   a=i*2*math.pi/N;P.append((math.cos(a)*w,(lo+hi)/2+math.sin(a)*(hi-lo)/2,z))
   if j:F.append(((j-1)*N+i,(j-1)*N+(i+1)%N,j*N+(i+1)%N,j*N+i))
 F.extend([tuple(range(N-1,-1,-1)),tuple(range(len(P)-N,len(P)))]);o=mesh(name,P,F,m,col=col)
 for p in o.data.polygons:p.use_smooth=True
 return o
def wheel(name,x,z,m,col,r=.34):
 P=[];F=[];N=24
 for d in [-.10,.10]:
  for i in range(N):
   a=i*math.pi*2/N;P.append((x+d,.35+r*math.cos(a),z+r*math.sin(a)))
 for i in range(N):F.append((i,(i+1)%N,N+(i+1)%N,N+i))
 F.extend([tuple(range(N-1,-1,-1)),tuple(range(N,2*N))]);mesh(name,P,F,m,col=col)
bodyM=[mat('vehicle paint '+str(i),col,.23,.55) for i,col in enumerate([(.53,.54,.56),(.06,.075,.09),(.42,.03,.035),(.20,.24,.26),(.7,.68,.60)])]
glass=mat('vehicle cabin glass',(.035,.063,.084),.12,.37);rubber=mat('rubber tires',(.018,.017,.016),.95);hub=mat('alloy wheels',(.22,.25,.28),.32,.67);head=mat('lit vehicle headlights',(.8,.85,.9),.22,em=((.86,.91,1),2.0));tail=mat('red vehicle tail lamps',(.36,.015,.012),.30,em=((1,.04,.02),1.3))
body_sections=[[-2.22,.67,.48,.73],[-2.08,.87,.38,.91],[-1.57,.92,.39,.96],[-.9,.93,.41,.98],[.55,.93,.41,1.03],[1.2,.91,.40,.95],[1.9,.87,.37,.82],[2.16,.72,.48,.73],[2.23,.48,.54,.68]]
cab_sections=[[-1.22,.70,.88,.98],[-.78,.76,.93,1.33],[-.45,.72,.94,1.51],[.28,.71,.94,1.52],[.78,.73,.92,1.38],[1.15,.77,.90,1.00]]
roof_sections=[[-.48,.65,1.45,1.53],[.12,.65,1.46,1.55],[.48,.61,1.43,1.51]]
cars=[]
for i,m in enumerate(bodyM):
 c=bpy.data.collections.new('generic physical sedan '+str(i));car_shell('sedan shell',body_sections,m,c);car_shell('cabin glass',cab_sections,glass,c);car_shell('painted roof',roof_sections,m,c)
 for x in [-.91,.91]:
  for z in [-1.3,1.3]:wheel('tire',x,z,rubber,c)
 for side in [-1,1]:
  for z,ma in [(2.21,head),(-2.21,tail)]:
   y=.68;xx=side*.56;mesh('vehicle lamps',[(xx-.20,y-.055,z),(xx+.20,y-.055,z),(xx+.20,y+.055,z),(xx-.20,y+.055,z)],[(0,1,2,3)],ma,col=c)
 cars.append(c)
for j,z in enumerate(np.arange(135,315,6.5)):
 z+=rng.uniform(-1.8,1.8);k=5 if j%2 else 6;x=road(z,k)+rng.choice([-1.65,0,1.65]);t=math.atan2(road(z+.25,k)-road(z-.25,k),.5);o=bpy.data.objects.new('generic distant traffic',None);bpy.context.collection.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=cars[j%len(cars)];o.location=B([x,floor(x,z)+.06,z]);o.rotation_euler[2]=-t+(math.pi if k==5 else 0)
# training-anchored curved, illuminated installation, coherent geometry (not a camera panel)
R=json.load(open(OUT/'entrance-geometry.json'))['landmarks'];A=np.array(R['left_outer_upper']['worldM']);B0=np.array(R['left_outer_lower']['worldM']);Ainner=np.array(R['inner_left_rim']['worldM']);motif=np.array(R['red_motif_center']['worldM'])
def cubic(P,t):
 t=np.asarray(t)[:,None];return (1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t*t*P[2]+t**3*P[3]
T=np.linspace(0,1,70)
outer=cubic(np.array([[A[0],A[1],A[2]],[A[0]+9,A[1]+.13,A[2]+1.7],[A[0]+17,-2.0,A[2]-8],[A[0]+15,-3.0,A[2]-16.5]]),T)
inner=cubic(np.array([[Ainner[0],Ainner[1],Ainner[2]],[Ainner[0]+3.5,Ainner[1]+.03,Ainner[2]-2.0],[Ainner[0]+5,-.8,Ainner[2]-8],[Ainner[0]+13,-3.05,Ainner[2]-12.0]]),T)
concrete=mat('installation pale concrete shell',(.40,.46,.46),.54);cyan=mat('installation exterior cyan display',(.035,.18,.24),.35,em=((.12,.78,1),2.0));warm=mat('installation amber illuminated interior',(.30,.15,.07),.40,em=((1,.48,.16),1.6));rim=mat('installation continuous light rim',(.75,.72,.58),.35,em=((1,.85,.48),2.2))
for name,path,mm in [('curved outer structure',outer,cyan),('curved inner structure',inner,warm)]:
 P=[];F=[]
 for j,p in enumerate(path):
  P.extend([p,(p[0],B0[1],p[2])])
  if j:k=len(P)-4;F.append((k,k+2,k+3,k+1))
 mesh(name,P,F,mm)
P=[];F=[]
for i,(a,b) in enumerate(zip(outer,inner)):
 P.extend([a,b])
 if i:k=len(P)-4;F.append((k,k+2,k+3,k+1))
mesh('curved sculptural continuous roof ribbon',P,F,concrete)
for name,path in [('outer LED seam',outer),('inner LED seam',inner)]:
 P=[];F=[]
 for j,p in enumerate(path):
  P.extend([p+np.array([0,.055,0]),p-np.array([0,.055,0])])
  if j:k=len(P)-4;F.append((k,k+2,k+3,k+1))
 mesh(name,P,F,rim)
# approximate interior area lamps create actual indirect light; no invented signage.
for i,p in enumerate([inner[14],outer[20],outer[46]]):
 ld=bpy.data.lights.new('installation diffuse light',type='AREA');ld.energy=100;ld.shape='DISK';ld.size=1.8;ld.color=(1,.63,.23) if i==0 else (.23,.78,1);o=bpy.data.objects.new('installation light',ld);bpy.context.collection.objects.link(o);o.location=B(p+np.array([0,.2,0]));o.rotation_euler=(Vector(B([0,-1,0]))).to_track_quat('-Z','Y').to_euler()
# Restore more ground-plane brightness without pretending it is a measured light field.
s.cycles.samples=64;s.cycles.use_denoising=False;s.render.threads=7
report={'nativeTextureReplacements':replacements,'road':'mapped centers and edges, lane paint/traffic inferred','syntheticTrafficInstances':len([o for o in bpy.data.objects if o.name.startswith('generic distant traffic')]),'entranceAnchors':{k:{'views':v['views'],'medianPx':v['medianPx'],'leaveOneOutMedianPx':v['leaveOneOutMedianPx']} for k,v in R.items()},'limits':'Actual source-derived base textures with physically simulated lighting; curved installation shape inferred; no heldout photo fit.'}
(OUT/'refinement-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'quality-pilot-refined.blend'))
