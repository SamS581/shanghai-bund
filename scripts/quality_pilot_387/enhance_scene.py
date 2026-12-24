"""Quality-first Bund pilot: import actual model geometry, photographed static material
textures, independent PBR vegetation assets and measured rail/lamp positions.
Geometry uses common survey coordinates, not camera-facing billboards. Unmeasured
architectural relief, planting positions and simulated people are explicitly estimates."""
from pathlib import Path
import bpy,math,gzip,json,numpy as np,random,struct
from mathutils import Vector,Matrix,Quaternion
ROOT=Path.cwd();REPO=ROOT/'bund-progress';AS=ROOT/'release382/Full-scene';OUT=ROOT/'quality-pilot-387'
M=json.load(open(AS/'scene-manifest.json'));osm=json.load(open(REPO/'data/bund-osm.json'));route=json.load(open(REPO/'data/reconstruction/mapillary-route-490.json'))
settings=json.load(gzip.open(OUT/'landmarks.json.gz'));rng=random.Random(1871)
def B(p):return (float(p[0]),float(-p[2]),float(p[1]))
def interp(a,z):return float(np.interp(z,[r[0] for r in a],[r[1] for r in a]))
def gy(x,z):
 a,b,c=M['pavement']['planeYXZ'];y=a*x+b*z+c
 for band in M['pavement']['planeBands']:
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];t=max(0,min(1,(z-l)/(h-l)));t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
path=sorted([(q[2],q[0]) for q in M['splat']['routePointsM']]);wn=sorted(M['westBorder']['nodes'],key=lambda q:q['zM'])
west=[(q['zM'],q['smoothOffsetM']) for q in wn];westH=[(q['zM'],q['smoothTopHeightM']) for q in wn];westDrop=[(q['zM'],q['smoothDropM']) for q in wn]
def cx(z):return interp(path,z)
def wx(z):return cx(z)+interp(west,z)
def baseEdge(z):
 for key,check in [('railNorthExtension',lambda z,n:z<n[-1]['zM']),('railExtension',lambda z,n:z>12)]:
  nodes=route.get(key,{}).get('nodes',[])
  if nodes and check(z,nodes):return cx(z)+max(3.5,interp([(q['zM'],q['offsetM']) for q in nodes],z))
 t=max(0,min(1,(-z-58)/14));t=t*t*(3-2*t);old=11.8+(z+63.9)*.045;n=route['rail']['xAtZMinus64']+route['rail']['dxDz']*(z+64);return old*(1-t)+n*t
profiles=[M['railDetail']]+[{**M['railDetail'],**q,'segments':[]} for q in M['railDetail'].get('segments',[])]
def edge(z):
 e=baseEdge(z)
 for q in profiles:
  l,h=q['rangeZ'];b=q.get('blendM',1)
  if l-b<=z<=h+b:
   t=(z-l+b)/b if z<l else (h+b-z)/b if z>h else 1;t=max(0,min(1,t));t=t*t*(3-2*t)
   return e*(1-t)+interp(q['curve'],z)*t
 return e
def height(z):
 for q in profiles:
  l,h=q['rangeZ']
  if l<=z<=h:return q.get('heightM',1.035)
 return 1.035
def mesh(name,P,F,material,uv=None,norm=None,collection=None):
 me=bpy.data.meshes.new(name);me.from_pydata([B(p) for p in P],[],F);me.update();o=bpy.data.objects.new(name,me);(collection or bpy.context.collection).objects.link(o)
 if material:me.materials.append(material)
 if uv is not None:
  layer=me.uv_layers.new(name='UVMap')
  for loop in me.loops:layer.data[loop.index].uv=uv[loop.vertex_index]
 if norm is not None:
  for p in me.polygons:p.use_smooth=True
  me.normals_split_custom_set_from_vertices([B(n) for n in norm])
 return o
def mat(name,color=(.5,.5,.5),rough=.7,metal=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal;return m
def image_node(m,path,uv=None,noncolor=False):
 n=m.node_tree.nodes.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(path),check_existing=True);n.interpolation='Linear';n.extension='REPEAT'
 if noncolor:n.image.colorspace_settings.name='Non-Color'
 if uv:m.node_tree.links.new(uv,n.inputs['Vector'])
 return n
def source_mat(name,src,color=(1,1,1),rough=.75,metal=0,alpha=False,repeat=(1,1)):
 m=mat(name,color,rough,metal);nt=m.node_tree;p=nt.nodes.get('Principled BSDF')
 uv=nt.nodes.new('ShaderNodeUVMap');uv.uv_map='UVMap';mapping=nt.nodes.new('ShaderNodeVectorMath');mapping.operation='MULTIPLY';mapping.inputs[1].default_value=(*repeat,1);nt.links.new(uv.outputs[0],mapping.inputs[0]);tex=image_node(m,src,mapping.outputs[0]);nt.links.new(tex.outputs[0],p.inputs['Base Color'])
 if alpha:nt.links.new(tex.outputs['Alpha'],p.inputs['Alpha'])
 return m
def delete_prefix(*prefix):
 for o in list(bpy.data.objects):
  if o.name.startswith(prefix):bpy.data.objects.remove(o,do_unlink=True)
def box(name,p,d,m,theta=0,bevel=0):
 x,y,z=p;w,h,l=d;P=[]
 for zz in [-l/2,l/2]:
  for yy in [-h/2,h/2]:
   for xx in [-w/2,w/2]:P.append([x+xx*math.cos(theta)+zz*math.sin(theta),y+yy,z-xx*math.sin(theta)+zz*math.cos(theta)])
 F=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
 o=mesh(name,P,F,m)
 layer=o.data.uv_layers.new(name='UVMap')
 for p0 in o.data.polygons:
  for j,li in enumerate(p0.loop_indices):layer.data[li].uv=[(0,0),(1,0),(1,1),(0,1)][j]
 if bevel:mod=o.modifiers.new('rounded manufactured edges','BEVEL');mod.width=bevel;mod.segments=2
 return o
def quad(name,P,m,uv=None):return mesh(name,P,[(0,1,2,3)],m,uv or [(0,0),(1,0),(1,1),(0,1)])
def visible_land(root):
 # No sky showing through the road or gaps in the modeled architectural context.
 P=[];F=[];uv=[]
 for z in range(-360,501,4):
  for x in [-400,wx(z)-1.65]:P.append([x,gy(wx(z),z)-interp(westDrop,z)-.17,z]);uv.append((x/4,z/4))
  if len(P)>2:k=len(P)-4;F.append((k,k+2,k+3,k+1))
 mesh('continuous solid lower street context',P,F,bpy.data.materials['PBR roadway'],uv)
def shell(name,q,h,dx,dz,m):
 ring=[(p[0]+dx-.45,p[1]+dz) for p in q['ring']];N=len(ring);bottom=-3.4;top=bottom+h;P=[];F=[];uv=[]
 for i,(x,z) in enumerate(ring):
  xx,zz=ring[(i+1)%N];w=math.hypot(xx-x,zz-z);k=len(P);P.extend([(x,bottom,z),(xx,bottom,zz),(xx,top,zz),(x,top,z)]);F.append((k,k+1,k+2,k+3));uv.extend([(0,0),(w/3.1,0),(w/3.1,h/3.4),(0,h/3.4)])
 k=len(P);P.extend([(x,top,z) for x,z in ring]);uv.extend([(x/3.1,z/3.1) for x,z in ring]);F.append(tuple(range(k,k+N)))
 return mesh(name,P,F,m,uv)
def generic_facade(name,modern=False):
 m=mat(name,(.4,.36,.32),.7);nt=m.node_tree;n=nt.nodes;l=nt.links;p=n.get('Principled BSDF');uv=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0])
 def calc(op,a,b=None):
  q=n.new('ShaderNodeMath');q.operation=op
  for j,t in enumerate([a,b]):
   if t is None:continue
   if isinstance(t,(int,float)):q.inputs[j].default_value=t
   else:l.new(t,q.inputs[j])
  return q.outputs[0]
 x=calc('FRACT',sep.outputs[0]);y=calc('FRACT',sep.outputs[1]);lower=.11 if modern else .22;upper=.89 if modern else .78
 k=calc('MULTIPLY',calc('MULTIPLY',calc('GREATER_THAN',x,lower),calc('LESS_THAN',x,upper)),calc('MULTIPLY',calc('GREATER_THAN',y,.16 if modern else .24),calc('LESS_THAN',y,.86 if modern else .79)))
 mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.17,.21,.23,1) if modern else (.42,.37,.31,1);mix.inputs[2].default_value=(.035,.055,.065,1);l.new(k,mix.inputs[0]);l.new(mix.outputs[0],p.inputs['Base Color'])
 q=n.new('ShaderNodeMapRange');q.inputs['To Min'].default_value=.72;q.inputs['To Max'].default_value=.22;l.new(k,q.inputs['Value']);l.new(q.outputs[0],p.inputs['Roughness'])
 bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.55;bump.inputs['Distance'].default_value=.06;bump.invert=True;l.new(k,bump.inputs['Height']);l.new(bump.outputs['Normal'],p.inputs['Normal'])
 return m
# 1. Replace the placeholders with explicit photo-informed architecture.
delete_prefix('measured facade','OSM ')
old={q['id']:q for q in M['historicConsensus']['rows']};models={q['id']:q for q in settings['landmarks']};westGeneric=generic_facade('context masonry with modeled window relief');eastGeneric=generic_facade('context glass curtainwall',True);report={'landmarks':[],'sourceLimits':'Measured static photo-derived textures contain some baked illumination; geometry from mapped footprints and architectural estimates, not full surveyed scan. Generic context is approximate.'}
for q in osm['west']:
 if q['id'] in ['160033736','178407326','178407323','178407328','178407330','178407333']:continue
 x=sum(a[0] for a in q['ring'])/len(q['ring']);z=sum(a[1] for a in q['ring'])/len(q['ring'])
 if math.hypot(x-57,z-208)>1200:continue
 landmark=models.get(q['id']);prior=old.get(q['id']);dx=dz=0
 if landmark and prior:dx=prior['frontXZ'][0]-landmark['frontEdge']['x'];dz=prior['frontXZ'][1]-landmark['frontEdge']['z']
 shell('solid building '+q['id'],q,landmark['bodyHeight'] if landmark else q['height'],dx,dz,westGeneric)
 if not landmark:continue
 nt=0
 for i,part in enumerate(landmark['parts']):
  v=part['material'];key='landmark '+q['id']+' part '+str(i);m=source_mat(key,REPO/v['texture'],tuple(v['color']),v['roughness'],v['metalness'],v['alphaTest']>0,tuple(v['repeat'])) if v['texture'] else mat(key,tuple(v['color']),v['roughness'],v['metalness'])
  P=np.asarray(part['position']).reshape(-1,3);P=P+np.array([dx,-3.4,dz]);F=np.asarray(part['indices']).reshape(-1,3);uv=np.asarray(part['uv']).reshape(-1,2);normal=np.asarray(part['normal']).reshape(-1,3)
  mesh(key,P,F,m,uv,normal);nt+=len(F)
 report['landmarks'].append({'id':q['id'],'name':q['name'],'translationM':[dx,-3.4,dz],'triangles':nt})
# Other bank context, preserve physically separated major skyline mass.
special={'10691100','165792123','376075961','40778038'};eastReport=[]
for q in osm['east']:
 if q['id'] in special:continue
 x=sum(a[0] for a in q['ring'])/len(q['ring']);z=sum(a[1] for a in q['ring'])/len(q['ring'])
 if math.hypot(x-57,z-208)>2300:continue
 shell('solid east context '+q['id'],q,q['height'],0,0,eastGeneric if q['height']>36 else westGeneric)
# 2. Measured landmark upper surfaces, near-independent physical backing below.
def vertex_color_mesh(name,file):
 raw=file.read_bytes();N,I=struct.unpack_from('<II',raw)
 assert len(raw)==8+24*N+4*I
 P=np.frombuffer(raw,dtype='<f4',count=N*3,offset=8).reshape(-1,3);C=np.frombuffer(raw,dtype='<f4',count=N*3,offset=8+12*N).reshape(-1,3);F=np.frombuffer(raw,dtype='<u4',count=I,offset=8+24*N).reshape(-1,3)
 m=mat(name,(.4,.4,.4),.52,.17);n=m.node_tree.nodes.new('ShaderNodeVertexColor');n.layer_name='actualRGB';m.node_tree.links.new(n.outputs['Color'],m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
 o=mesh(name,P,F,m);a=o.data.color_attributes.new(name='actualRGB',type='FLOAT_COLOR',domain='POINT')
 C=np.clip(C,0,1);C=np.where(C<=.04045,C/12.92,((C+.055)/1.055)**2.4);AA=np.ones((N,4),dtype='f4');AA[:,:3]=C;a.data.foreach_set('color',AA.ravel());return len(F)
for key in ['pearlLandmark','upperLandmarks','eastFacadeLandmarks']:
 eastReport.append({'layer':key,'triangles':vertex_color_mesh('measured '+key,AS/M[key]['file'])})
def loft(name,x,z,sections,mat0,sides=48,tri=False):
 P=[];F=[];uv=[]
 for j,(y,r,theta) in enumerate(sections):
  for i in range(sides):
   a=i*2*math.pi/sides;rr=r*(.86+.14*math.cos(3*a)) if tri else r;P.append((x+rr*math.cos(a+theta),y,z+rr*math.sin(a+theta)));uv.append((i/sides*24,y/3.5))
   if j:F.append(((j-1)*sides+i,(j-1)*sides+(i+1)%sides,j*sides+(i+1)%sides,j*sides+i))
 F.extend([tuple(reversed(range(sides))),tuple(range(len(P)-sides,len(P)))]);o=mesh(name,P,F,mat0,uv)
 for p in o.data.polygons:p.use_smooth=True
 return o
ax=M['upperLandmarks']['axes']
loft('Shanghai Tower physical lower shell',*ax[0]['axisXZ'],[(y,54-(54-43)*y/310,1.15*y/310) for y in np.linspace(-4,310,32)],eastGeneric,64,True)
loft('SWFC physical lower shell',*ax[1]['axisXZ'],[(-4,42,.22),(260,36,.22)],eastGeneric,4)
for i in range(10):loft('Jin Mao physical stepped lower tier',*ax[2]['axisXZ'],[(i*30-4,36-1.45*i,math.pi/8),((i+1)*30-4,35-1.45*i,math.pi/8)],eastGeneric,8)
axis=M['pearlLandmark']['axisXZ'];pearlSupport=mat('Pearl structural concrete',(.42,.36,.32),.64)
def rod(name,a,b,r,m,n=10):
 a=np.array(a,dtype=float);b=np.array(b,dtype=float);d=b-a;unit=d/np.linalg.norm(d);axis=np.cross(unit,[0,1,0] if abs(unit[1])<.9 else [1,0,0]);axis/=np.linalg.norm(axis);axis2=np.cross(unit,axis);P=[];F=[]
 for p in [a,b]:
  for i in range(n):
   t=i*2*math.pi/n;P.append(p+r*(axis*math.cos(t)+axis2*math.sin(t)))
 for i in range(n):F.append((i,(i+1)%n,n+(i+1)%n,n+i))
 F.extend([tuple(range(n-1,-1,-1)),tuple(range(n,n*2))]);return mesh(name,P,F,m)
for i in range(3):
 a=i*2*math.pi/3;rod('Pearl support pier',(axis[0]+math.cos(a)*37,-4,axis[1]+math.sin(a)*37),(axis[0]+math.cos(a)*7,105,axis[1]+math.sin(a)*7),5,pearlSupport,20)
report['eastMeasured']=eastReport
# 3. Physical promenade: observed texture atlas modulates real grain/normals.
delete_prefix('continuous promenade','seawall','rail','upright','lower street','planting curb','hedge core')
visible_land(ROOT)
stone=bpy.data.materials['PBR granite tiles'];wall=bpy.data.materials['stone structure'];metal=bpy.data.materials['dark powder-coated iron']
def groundmat(tile):
 m=mat('texture atlas pavement '+tile['tile'],(.45,.45,.45),.68);n=m.node_tree.nodes;l=m.node_tree.links;p=n.get('Principled BSDF');uv=n.new('ShaderNodeUVMap');uv.uv_map='UVMap';detail=n.new('ShaderNodeUVMap');detail.uv_map='DetailUV'
 photo=image_node(m,AS/tile['file'],uv.outputs[0]);photo.extension='CLIP';detailColor=image_node(m,REPO/'public/materials/granite_tile_04_color.webp',detail.outputs[0]);rough=image_node(m,REPO/'public/materials/granite_tile_04_roughness.webp',detail.outputs[0],True);normal=image_node(m,REPO/'public/materials/granite_tile_04_normal.webp',detail.outputs[0],True)
 # Subtle material grain with a measured broad pavement band, not an image warped by viewer.
 gray=n.new('ShaderNodeRGBToBW');l.new(detailColor.outputs['Color'],gray.inputs[0]);r=n.new('ShaderNodeMapRange');r.inputs['From Min'].default_value=.03;r.inputs['From Max'].default_value=.32;r.inputs['To Min'].default_value=.84;r.inputs['To Max'].default_value=1.16;l.new(gray.outputs[0],r.inputs[0])
 mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1;l.new(photo.outputs[0],mul.inputs[1]);l.new(r.outputs[0],mul.inputs[2]);mix=n.new('ShaderNodeMixRGB');l.new(photo.outputs['Alpha'],mix.inputs[0]);l.new(detailColor.outputs['Color'],mix.inputs[1]);l.new(mul.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],p.inputs['Base Color'])
 l.new(rough.outputs[0],p.inputs['Roughness']);bump=n.new('ShaderNodeNormalMap');bump.uv_map='DetailUV';bump.inputs['Strength'].default_value=.4;l.new(normal.outputs[0],bump.inputs['Color']);l.new(bump.outputs[0],p.inputs['Normal']);return m
for tile in M['coherentPavement']['tiles']:
 x0,z0,x1,z1=tile['boundsXZ'];P=[];uv=[];F=[];D=[]
 for z in np.linspace(z0,z1,int(math.ceil((z1-z0)/.75))+1):
  # Full actual observed width clipped to the measured physical promenade.
  for x in [wx(z),edge(z)]:
   P.append((x,gy(x,z),z));uv.append(((x-x0)/(x1-x0),1-(z-z0)/(z1-z0)));D.append((x/1.5,z/1.5))
  if len(P)>2:k=len(P)-4;F.append((k,k+2,k+3,k+1))
 o=mesh('photographic paving band '+tile['tile'],P,F,groundmat(tile),uv);layer=o.data.uv_layers.new(name='DetailUV')
 for li in o.data.loops:layer.data[li.index].uv=D[li.vertex_index]
# Western continuous built border with exact measured hedge height and estimated depth.
P=[];F=[];UV=[]
for z in np.linspace(-200,294,495):
 w=wx(z);y=gy(w,z);drop=interp(westDrop,z);h=interp(westH,z)
 cross=[(w,y+.05),(w-.28,y+.24),(w-1.6,y+.24),(w-1.65,y-drop-.18)]
 P.extend([(a,b,z) for a,b in cross]);UV.extend([(z/2,j*.3) for j in range(len(cross))])
 if len(P)>4:
  k=len(P)-8
  for j in range(3):F.append((k+j,k+4+j,k+5+j,k+j+1))
mesh('continuous measured-profile western retaining and planting stone',P,F,wall,UV)
# Physical railing steered by measured curve; generic context segments explicit.
pierMat=source_mat('rail actual granite surface',AS/M['railDetail']['stoneFrontFile'],rough=.72)
P=[];F=[];UV=[]
for z in np.linspace(-201,294,497):
 x=edge(z);y=gy(x,z);P.extend([(x,y,z),(x+.10,-5.55,z)]);UV.extend([(z/4,y/4),(z/4,-5.55/4)])
 if len(P)>2:k=len(P)-4;F.append((k,k+2,k+3,k+1))
mesh('continuous physical seawall',P,F,wall,UV)
# sweep measured rails continuously rather than tiny disconnected pieces
def rail_tube(label,z0,z1,h,r,m,sides=8):
 zz=np.linspace(z0,z1,int((z1-z0)/.45)+2);P=[];F=[]
 for j,z in enumerate(zz):
  x=edge(z);y=gy(x,z)+h(z)
  for k in range(sides):a=k*2*math.pi/sides;P.append((x+r*math.cos(a),y+r*math.sin(a),z))
  if j:
   for k in range(sides):F.append(((j-1)*sides+k,(j-1)*sides+(k+1)%sides,j*sides+(k+1)%sides,j*sides+k))
 return mesh(label,P,F,m)
rail_tube('solid continuous rail cap',-201,294,lambda z:height(z),.045,metal)
for j in range(8):rail_tube('steel tension wire '+str(j),-201,294,lambda z,j=j:.25+(height(z)-.32)*(j+1)/9,.0085,metal,6)
for z in np.arange(-200.5,294,1.2):
 x=edge(z);y=gy(x,z);rod('leaning steel post',(x-.22,y+.10,z),(x,y+height(z)-.04,z),.026,metal,8)
measured=[]
for q in profiles:
 for pr in q.get('piers',[]):
  x,z=pr['frontCenterXZ'];y=gy(x,z);t=pr.get('tangentAngleRad',0);dep=pr['depthM'];width=pr['widthM'];h=pr['heightM'];xx=x+math.cos(t)*dep/2;zz=z-math.sin(t)*dep/2
  box('measured granite pier',(xx,y+h/2-.03,zz),(dep,h-.06,width),pierMat,t,.012);box('pier cap',(xx,y+h-.025,zz),(dep+.045,.05,width+.045),pierMat,t,.008);measured.append(z)
for z in np.arange(-195,294,10.4):
 if min([abs(z-v) for v in measured] or [100])<5.0:continue
 x=edge(z);y=gy(x,z);box('inferred granite pier',(x,y+.45,z),(.50,.90,.50),pierMat,bevel=.012);box('inferred pier cap',(x,y+.94,z),(.60,.075,.60),pierMat,bevel=.01)
lampMat=mat('lamp glass opal',(.8,.72,.48),.28);p=lampMat.node_tree.nodes.get('Principled BSDF');p.inputs['Emission Color'].default_value=(1,.71,.30,1);p.inputs['Emission Strength'].default_value=3
measlamps=[]
for fn in ['mapillary-route-lamps.json','mapillary-far-south-lamps.json','mapillary-next-south-lamps.json','mapillary-next-north-lamps.json','mapillary-490-south-lamps.json']:
 q=json.load(open(REPO/'data/reconstruction'/fn))
 for f in q['fixtures']:
  x,_,z=f['centerWorldM'];h=f['heightAboveFittedGroundM'];
  if not -201<=z<=294 or min([abs(z-j[1]) for j in measlamps] or [99])<1.5:continue
  measlamps.append([x,z,h]);y=gy(x,z)+h-.08
  rod('lamp pole',(x,gy(x,z),z),(x,y-.31,z),.033,metal,16)
  loft('luminous lamp shade',x,z,[(y-.28,.10,0),(y-.17,.14,0),(y+.1,.195,0),(y+.23,.185,0),(y+.28,.15,0)],lampMat,40)
  loft('lamp roof',x,z,[(y+.23,.20,0),(y+.29,.16,0),(y+.36,.055,0)],metal,32)
  if 180<z<270:
   ld=bpy.data.lights.new('warm real lamp',type='POINT');ld.energy=65;ld.color=(1,.74,.45);ld.shadow_soft_size=.15;lo=bpy.data.objects.new('lamp light',ld);bpy.context.collection.objects.link(lo);lo.location=B([x,y,z])
report['rail']={'measuredPiers':len(measured),'measuredLampPositions':len(measlamps),'rest':'inferred rails and repeating piers'}
# 4. Measured bench, and photo-informed repeat row. Tops are proper wood solids.
benchfit=json.load(open(ROOT/'bench-fit-384/report.json'));benchTop=source_mat('actual bench top wood',ROOT/'bench-texture-384/bench-west-top-384.webp',rough=.48);benchFront=source_mat('actual bench front',ROOT/'bench-texture-384/bench-west-front-384.webp',rough=.75);wood=source_mat('bench wood texture',REPO/'public/materials/bund-bench-wood-2022.webp',rough=.53);benchStone=source_mat('bench stone texture',REPO/'public/materials/bund-bench-stone-2022.webp',rough=.8)
for z in np.arange(183,271,5.7):
 if abs(z-benchfit['centerXZ'][1])<3:continue
 x=wx(z)+.77;y=gy(x,z);theta=math.atan2(wx(z+.1)-wx(z-.1),.2);box('photo-guided bench stone base',(x,y+.18,z),(.46,.36,3.8),benchStone,theta,.04);box('photo-guided timber bench top',(x,y+.40,z),(.50,.09,4.02),wood,theta,.015)
P=benchfit['candidateCorners'];mesh('actual measured bench top',P[:4],[(0,1,2,3)],benchTop,[(0,1),(1,1),(1,0),(0,0)]);quad('actual measured bench front',[P[3],P[2],P[4],P[5]],benchFront,[(0,1),(1,1),(1,0),(0,0)]);box('measured bench backing',(benchfit['centerXZ'][0],(P[0][1]+P[4][1])/2,benchfit['centerXZ'][1]),(.34,.40,3.98),benchStone,benchfit['yawRad'],.015)
report['benches']={'measured':1,'others':'photo-guided estimates'}
# 5. Real 3D botanical analogs, shared meshes/physically shaded material.
def import_asset(path,name):
 before=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=str(path));objs=[o for o in bpy.data.objects if o not in before and o.type=='MESH'];assert objs,path
 collection=bpy.data.collections.new('private instancing source '+name);bounds=[]
 for o in objs:
  world=o.matrix_world.copy();bounds.extend([world@Vector(v) for v in o.bound_box])
  for co in list(o.users_collection):co.objects.unlink(o)
  collection.objects.link(o);o.parent=None;o.matrix_world=world
 mi=np.min(np.array(bounds),axis=0);ma=np.max(np.array(bounds),axis=0);collection.instance_offset=Vector([(mi[0]+ma[0])/2,(mi[1]+ma[1])/2,mi[2]])
 return collection,ma-mi
def place(col,name,pos,scale=(1,1,1),yaw=0):
 o=bpy.data.objects.new(name,None);bpy.context.collection.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=col;o.location=B(pos);o.scale=scale;o.rotation_euler[2]=yaw;return o
tree,td=import_asset(OUT/'assets/tree_small_02/tree_small_02_1k.gltf','tree small 02')
shrubs,sd=import_asset(OUT/'assets/shrub_04/shrub_04_1k.gltf','shrub 04')
# dense clipped hedge uses actual measured profile shape and natural leaf clusters
hedgeFace=source_mat('photo-derived hedge interior',AS/M['westBorder']['hedgeFaceFile'],rough=.88,repeat=(2,1))
# core has a real photographed leafy color, external 3D leaf cluster cards break profile edges.
for z in np.arange(158,278,.85):
 w=wx(z);y=gy(w,z);h=interp(westH,z)
 box('hedge interior core',(w-.84,y+.30+max(.20,h-.30)/2,z),(.94,max(.20,h-.30),.86),hedgeFace)
 scale=(.7/sd[0],.85/sd[1],max(.3,h-.24)/sd[2])
 place(shrubs,'hedge live leaves',(w-.72,y+.27,z),scale,rng.uniform(-.2,.2))
# Source photo shows trees in the lower road/terrace. Tree centers are photo-guided estimates,
# not individual surveyed coordinates. The high-quality 3D botanical analog is instanced.
trees=[]
for z in np.arange(155,282,9.1):
 x=wx(z)-rng.uniform(5.3,8.0);base=gy(wx(z),z)-interp(westDrop,z)-.15;h=rng.uniform(3.3,5.2);s=h/td[2];place(tree,'roadside botanical tree',(x,base,z),(s,s,s),rng.uniform(0,6.28));trees.append([float(x),float(z),float(h)])
report['vegetation']={'treeSource':'Poly Haven Tree Small 02 CC0 Rico Cilliers, analogue','shrubSource':'Poly Haven Shrub 04 CC0 Rico Cilliers, analogue','treeInstances':len(trees),'hedge':'measured border profile with repeated leaf clusters','positions':'photo guided, not survey of individual trees'}
# 6. Fixed synthetic crowd optional; original full-resolution models instead of lower web LOD.
people=[]
for path0 in (OUT/'assets/people').glob('*.glb'):
 c,d=import_asset(path0,path0.stem);people.append((c,d))
if people:
 for j,z in enumerate(np.linspace(200,253,27)):
  z+=rng.uniform(-.8,.8);left=wx(z)+2;right=edge(z)-1.2
  if right<=left:continue
  x=rng.uniform(left,right)
  # Don't target held-out individual people; anonymous plausible positions only.
  if math.hypot(x-58.9986,z-229.18)<2.0:continue
  col,d=people[j%len(people)];h=rng.uniform(1.58,1.85);sc=h/d[2];o=place(col,'synthetic visitor',(x,gy(x,z)+.02,z),(sc,sc,sc),rng.uniform(0,6.28));o.hide_render=True
 report['crowd']={'models':len(people),'optional':True,'defaultHiddenForStaticQA':True,'limits':'Synthetic static people, not real visitors; varied anonymous estimated placement'}
# 7. Real sky environment mapped as a physically lit world. No flat blue color.
sce=bpy.context.scene;world=sce.world;world.use_nodes=True;n=world.node_tree.nodes;l=world.node_tree.links;n.clear();bg=n.new('ShaderNodeBackground');bg.inputs['Strength'].default_value=.72;out=n.new('ShaderNodeOutputWorld')
env=n.new('ShaderNodeTexEnvironment');env.image=bpy.data.images.load(str(AS/M['environment']['skyFile']),check_existing=True)
coord=n.new('ShaderNodeTexCoord');mapping=n.new('ShaderNodeMapping');mapping.inputs['Rotation'].default_value=(0,0,math.pi/2);l.new(coord.outputs['Generated'],mapping.inputs[0]);l.new(mapping.outputs[0],env.inputs[0]);l.new(env.outputs[0],bg.inputs[0]);l.new(bg.outputs[0],out.inputs[0])
for o in bpy.data.objects:
 if o.type=='LIGHT' and o.data.type=='SUN':o.data.energy=.20;o.rotation_euler=(math.radians(87),0,math.radians(250))
sce.render.engine='CYCLES';sce.cycles.device='CPU';sce.cycles.samples=64;sce.cycles.use_denoising=False;sce.cycles.max_bounces=5;sce.cycles.diffuse_bounces=2;sce.cycles.glossy_bounces=2;sce.cycles.transparent_max_bounces=8;sce.render.threads_mode='FIXED';sce.render.threads=7
sce.view_settings.view_transform='AgX';sce.view_settings.look='AgX - Medium High Contrast';sce.view_settings.exposure=.40
sce.render.resolution_x=sce.render.resolution_y=768;sce.render.resolution_percentage=100
(OUT/'scene-report.json').write_text(json.dumps(report,indent=2));print('scene report',report,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'quality-pilot.blend'))
