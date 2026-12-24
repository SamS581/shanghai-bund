"""Quality-first physically based reconstruction pilot, measured sources and mapped solids.
Standalone Blender scene; no splat, billboards or source-camera projection during rendering.
Actual source-derived textures remain appearance/baked illumination unless explicitly de-lit.
Early geometry baseline, not a claim of finished photorealism."""
import bpy, math, json, struct, numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
ROOT=Path.cwd();REPO=ROOT/'bund-progress';AS=ROOT/'release382/Full-scene';OUT=ROOT/'quality-pilot-386';OUT.mkdir(exist_ok=True)
M=json.load(open(AS/'scene-manifest.json'));osm=json.load(open(REPO/'data/bund-osm.json'));route=M['splat']['routePointsM']
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
def B(p):return (p[0],-p[2],p[1])
def mat(name,color,rough=.65,metal=0,tex=None,normal=None,roughtex=None,scale=1):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;p=n.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal
 if tex:
  uv=n.new('ShaderNodeTexCoord');mapping=n.new('ShaderNodeMapping');mapping.inputs['Scale'].default_value=(scale,scale,scale);l.new(uv.outputs['UV'],mapping.inputs['Vector'])
  for f,key in [(tex,'Base Color'),(roughtex,'Roughness'),(normal,'Normal')]:
   if not f:continue
   im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(f),check_existing=True);l.new(mapping.outputs[0],im.inputs[0])
   if key!='Base Color':im.image.colorspace_settings.name='Non-Color'
   if key=='Normal':nn=n.new('ShaderNodeNormalMap');nn.inputs['Strength'].default_value=.65;l.new(im.outputs['Color'],nn.inputs['Color']);l.new(nn.outputs['Normal'],p.inputs['Normal'])
   else:l.new(im.outputs['Color'],p.inputs[key])
 return m
def mesh(name,P,F,material,UV=None):
 me=bpy.data.meshes.new(name);me.from_pydata([B(p) for p in P],[],F);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);o.data.materials.append(material)
 if UV is not None:
  layer=me.uv_layers.new()
  for loop in me.loops:layer.data[loop.index].uv=UV[loop.vertex_index]
 return o
def quad(name,P,m,uv=None):return mesh(name,P,[(0,1,2,3)],m,uv or [(0,0),(1,0),(1,1),(0,1)])
def box(name,p,d,m):
 bpy.ops.mesh.primitive_cube_add(size=1,location=B(p));o=bpy.context.object;o.name=name;o.dimensions=(d[0],d[2],d[1]);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.data.materials.append(m);return o
def beam(name,a,b,r,m):
 a,b=Vector(B(a)),Vector(B(b));d=b-a
 bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=r,depth=d.length,location=(a+b)/2);o=bpy.context.object;o.name=name;o.rotation_euler=d.to_track_quat('Z','Y').to_euler();o.data.materials.append(m);return o
def gy(x,z):
 a,b,c=M['pavement']['planeYXZ'];y=a*x+b*z+c
 for band in M['pavement']['planeBands']:
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];t=max(0,min(1,(z-l)/(h-l)));t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def interp(ar,z):
 return float(np.interp(z,[a[0] for a in ar],[a[1] for a in ar]))
path=sorted([(q[2],q[0]) for q in route]);west=sorted([(q['zM'],q['smoothOffsetM']) for q in M['westBorder']['nodes']]);rail=M['railDetail']['curve']
def cx(z):return interp(path,z)
def westX(z):return cx(z)+interp(west,z)
def edge(z):return interp(rail,z) if rail[0][0]<=z<=rail[-1][0] else cx(z)+5.0
a=REPO/'public/materials'
stone=mat('PBR granite tiles',(0.45,0.45,0.45),.63,tex=a/'granite_tile_04_color.webp',normal=a/'granite_tile_04_normal.webp',roughtex=a/'granite_tile_04_roughness.webp')
asphalt=mat('PBR roadway',(0.12,.12,.12),.8,tex=a/'asphalt_01_color.webp',normal=a/'asphalt_01_normal.webp',roughtex=a/'asphalt_01_roughness.webp')
wall=mat('stone structure',(.40,.39,.35),.72,tex=a/'sandstone_blocks_04_color.webp',normal=a/'sandstone_blocks_04_normal.webp',roughtex=a/'sandstone_blocks_04_roughness.webp')
steel=mat('dark powder-coated iron',(.035,.041,.042),.36,.75);hedge=mat('hedge core',(.025,.07,.012),.88)
water=mat('rough Huangpu water',(.045,.085,.09),.16,.09);n=water.node_tree.nodes;l=water.node_tree.links;p=n.get('Principled BSDF');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=4.0;noise.inputs['Detail'].default_value=4.;coord=n.new('ShaderNodeTexCoord');l.new(coord.outputs['Object'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.35;bump.inputs['Distance'].default_value=.033;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],p.inputs['Normal']);p.inputs['IOR'].default_value=1.333
# Continuous solid surfaces, long contextual shoreline. 250m pilot surroundings.
P=[];F=[];uv=[]
for z in range(80,351,2):
 for x in [westX(z),edge(z)]:P.append([x,gy(x,z),z]);uv.append((x/1.5,z/1.5))
 if len(P)>2:k=len(P)-4;F.append((k,k+1,k+3,k+2))
mesh('continuous promenade deck',P,F,stone,uv)
for z in range(80,350,3):
 ze=z+3;x=edge(z);xx=edge(ze);y=gy(x,z);yy=gy(xx,ze)
 quad('seawall',[(x,y,z),(xx,yy,ze),(xx,-5.6,ze),(x,-5.6,z)],wall,[(z/4,y/4),(ze/4,yy/4),(ze/4,-1.4),(z/4,-1.4)])
 quad('lower street',[(westX(z)-40,y-1.4,z),(westX(ze)-40,yy-1.4,ze),(westX(ze),yy-1.4,ze),(westX(z),y-1.4,z)],asphalt,[(0,z/3),(0,ze/3),(13,ze/3),(13,z/3)])
 if 170<=z<=260:
  h=1.17
  for yy0 in [.30,.48,.66,.84,1.02,h]:beam('rail',[x,y+yy0,z],[xx,yy+yy0,ze],.035 if yy0==h else .009,steel)
  beam('upright',[x-.20,y+.05,z],[x,y+h,z],.045,steel)
  w=westX(z);box('planting curb',[w-.6,y+.3,z+1.5],[1.1,.6,3],wall);box('hedge core',[w-.7,y+.68,z+1.5],[1.1,.55,3],hedge)
quad('river',[(8,-5.55,-900),(1400,-5.55,-900),(1400,-5.55,1100),(8,-5.55,1100)],water)
# Solid map context at recorded footprints, not projected camera planes.
building=mat('stone building backing',(.38,.36,.32),.78);glass=mat('distant modern glass',(.19,.24,.28),.22,.48)
def footprint(q,material):
 ring=q['ring'];H=q['height'];x=sum(p[0] for p in ring)/len(ring);z=sum(p[1] for p in ring)/len(ring)
 if math.hypot(x-57,z-208)>2100:return
 top=H-4;n=len(ring);P=[(x,-4,z) for x,z in ring]+[(x,top,z) for x,z in ring];F=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)];F.append(tuple(range(n,2*n)));mesh('OSM '+q['id']+' '+q['name'],P,F,material)
for q in osm['west']:footprint(q,building)
for q in osm['east']:footprint(q,glass)
# Independent photo-mesh faces, actual rectification, one physical surface each.
for q in M['historicConsensus']['rows']:
 f=AS/q['mesh'];raw=f.read_bytes();N,I=struct.unpack_from('<II',raw);assert len(raw)==8+N*20+I*4
 P=np.frombuffer(raw,dtype='<f4',count=N*3,offset=8).reshape(-1,3);uv=np.frombuffer(raw,dtype='<f4',count=N*2,offset=8+N*12).reshape(-1,2);F=np.frombuffer(raw,dtype='<u4',count=I,offset=8+N*20).reshape(-1,3)
 tex=AS/q['texture'];fm=mat('measured facade '+q['id'],(.4,.4,.4),.78,tex=tex)
 mesh('measured facade '+q['id'],P.tolist(),F.tolist(),fm,uv.tolist())
# Sky/world and physical illumination. Dusk texture color is not fully intrinsic.
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=64;s.cycles.use_denoising=False
s.world.use_nodes=True;n=s.world.node_tree.nodes;l=s.world.node_tree.links;bg=n.get('Background');sky=n.new('ShaderNodeTexSky');sky.sky_type='NISHITA';sky.sun_elevation=math.radians(14);sky.sun_rotation=math.radians(250);sky.sun_disc=False;l.new(sky.outputs[0],bg.inputs[0]);bg.inputs['Strength'].default_value=.35
bpy.ops.object.light_add(type='SUN',location=(0,0,20));sun=bpy.context.object;sun.rotation_euler=(math.radians(67),math.radians(-10),math.radians(250));sun.data.energy=1.7;sun.data.angle=.07
bpy.ops.object.camera_add(location=B([55.5,gy(55.5,208)+1.65,208]));cam=bpy.context.object;cam.rotation_euler=Vector(B([-1,.01,0])).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;cam.data.clip_end=5000;s.camera=cam
s.render.resolution_x=768;s.render.resolution_y=432;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.filepath=str(OUT/'initial-west.png');s.view_settings.view_transform='AgX';s.render.threads_mode='FIXED';s.render.threads=7
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'quality-pilot.blend'));bpy.ops.render.render(write_still=True)
