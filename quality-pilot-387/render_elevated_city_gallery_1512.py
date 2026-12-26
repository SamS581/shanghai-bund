"""Actual physical elevated gallery comparison with new map/raster city
context. Same previous camera, gallery and illustrative overcast.
Broad city footprints/height estimates, not survey-complete realism.
Also render a shifted glass pane and an open 546m context (no claim of
Shanghai Tower interior). Efficient numeric mesh transfer.
"""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'journey-expansion-1493/elevated-city-1506';out=d/'actual-1512';out.mkdir(exist_ok=True)
# Reuse exactly prior actual gallery prototype / hidden source proxy policy.
src=(p/'render_pearl_gallery_pilot_1499.py').read_text();exec(compile(src.split('results=[]')[0],'gallery_baseline','exec'))
d=p/'journey-expansion-1493/elevated-city-1506';out=d/'actual-1512'
T=json.load(open(d/'city-mesh-1510-public.json'))
def lin(a):
 a=np.asarray(a);return tuple(float(x)for x in np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4))
def basic(name,color,rough=.7,metal=0.0):
 m=bpy.data.materials.new('1512 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
def mathnode(n,l,op,a,b=None):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if v is None:continue
  if isinstance(v,(int,float,np.number)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
B=np.load(d/'elevated-buildings-1510-mesh.npz');pal=B['roofPaletteSRGB'];materials=[]
# Coherent broad palette, inferred façade rhythm at distance. Not actual
# building windows; no nighttime random emission or absolute light claim.
for i,c in enumerate(pal):
 mat=basic(f'context facade {i}',lin(.55*c+.45*np.array([.55,.55,.53])),.62);n=mat.node_tree.nodes;l=mat.node_tree.links;b=n.get('Principled BSDF')
 geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);no=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Normal'],no.inputs[0]);domin=mathnode(n,l,'GREATER_THAN',mathnode(n,l,'ABSOLUTE',no.outputs['X']),mathnode(n,l,'ABSOLUTE',no.outputs['Y']))
 def band(v,pitch,lo,hi):
  x=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',v,pitch))
  return mathnode(n,l,'MULTIPLY',mathnode(n,l,'GREATER_THAN',x,lo),mathnode(n,l,'LESS_THAN',x,hi))
 X=band(sep.outputs['X'],2.6,.12,.76);Y=band(sep.outputs['Y'],2.6,.12,.76);Z=band(sep.outputs['Z'],3.3,.18,.74);w=mathnode(n,l,'MULTIPLY',mathnode(n,l,'ADD',mathnode(n,l,'MULTIPLY',Y,domin),mathnode(n,l,'MULTIPLY',X,mathnode(n,l,'SUBTRACT',1.,domin))),Z)
 mix=n.new('ShaderNodeMixRGB');l.new(w,mix.inputs[0]);mix.inputs[1].default_value=b.inputs['Base Color'].default_value;mix.inputs[2].default_value=(*lin(.45*c+.55*np.array([.25,.32,.37])),1);l.new(mix.outputs[0],b.inputs['Base Color']);materials.append(mat)
for i,c in enumerate(pal):materials.append(basic(f'context roof {i}',lin(c),.77))
def import_mesh(data,name,mats,building=False):
 V=data['V'];F=data['F'].astype('i4');M=data['M'].astype('i4');xyz=np.stack([V[:,0],-V[:,2],V[:,1]],1).astype('f4')
 # Roof and terrain normals point up; building exterior walls outward.
 if building:F[M<10]=F[M<10][:,[0,2,1]];roof=M>=10
 else:roof=np.ones(len(M),bool)
 ii=np.flatnonzero(roof);a=xyz[F[ii,1]]-xyz[F[ii,0]];b=xyz[F[ii,2]]-xyz[F[ii,0]];flip=ii[np.cross(a,b)[:,2]<0];F[flip]=F[flip][:,[0,2,1]]
 mesh=bpy.data.meshes.new(name);mesh.vertices.add(len(V));mesh.vertices.foreach_set('co',xyz.ravel());mesh.loops.add(F.size);mesh.loops.foreach_set('vertex_index',F.ravel());mesh.polygons.add(len(F));mesh.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*3);mesh.polygons.foreach_set('loop_total',np.full(len(F),3,'i4'));mesh.update(calc_edges=False)
 for m in mats:mesh.materials.append(m)
 mesh.polygons.foreach_set('material_index',M);o=bpy.data.objects.new(name,mesh);s.collection.objects.link(o);print('1512 mesh',name,len(V),len(F),flush=True);return o
bo=import_mesh(B,'1512 elevated mapped building context',materials,True)
terrain=[basic('distant land',(.23,.24,.22),.92),basic('physical water context',(.055,.10,.12),.22,.15),basic('mapped green areas',(.075,.14,.048),.88),basic('inferred width road asphalt',(.13,.14,.14),.85),basic('mapped pedestrian path',(.31,.32,.30),.88)]
# Actual 10m ground-only source atlas, building/water masked. Use WGS
# metric mapping as same OSM origin, no projected photographic cameras.
D0=json.load(open(d/'ground-1511-public.json'));G=json.load(open(d.parent/'journey-map-plan-1493-public.json'));o0=G['originWGS84'];bbox=(121.42,31.18,121.57,31.30);xmin=(bbox[0]-o0['lon'])*o0['metersPerDegLon'];xmax=(bbox[2]-o0['lon'])*o0['metersPerDegLon'];zmin=(o0['lat']-bbox[3])*o0['metersPerDegLat'];zmax=(o0['lat']-bbox[1])*o0['metersPerDegLat'];m=terrain[0];n=m.node_tree.nodes;l=m.node_tree.links;geo=n.new('ShaderNodeNewGeometry');xyz=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],xyz.inputs[0]);uv=n.new('ShaderNodeCombineXYZ');l.new(mathnode(n,l,'DIVIDE',mathnode(n,l,'SUBTRACT',xyz.outputs[0],xmin),xmax-xmin),uv.inputs[0]);l.new(mathnode(n,l,'DIVIDE',mathnode(n,l,'ADD',xyz.outputs[1],zmax),zmax-zmin),uv.inputs[1]);tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(d/'sentinel-land-ground-1511.png'));tex.extension='CLIP';l.new(uv.outputs[0],tex.inputs['Vector']);l.new(tex.outputs['Color'],n.get('Principled BSDF').inputs['Base Color'])
to=import_mesh(np.load(d/'elevated-terrain-1510-mesh.npz'),'1512 actual mapped land and river context',terrain)
# Existing exact-geometry blocks remain. New broad terrain sits 3cm
# below old street plane; new water below previously modeled water.
s.cycles.samples=10;s.cycles.adaptive_threshold=.065;s.render.resolution_x=768;s.render.resolution_y=576;s.render.use_persistent_data=False
if hasattr(s.cycles,'use_light_tree'):s.cycles.use_light_tree=False
# Reuse exact prior camera and actual physical setup; shifted pane
# and 546m open context are different views and explicitly labeled.
cases=[('glass-down-west-day',math.pi,-1.,-2.65,False),('gallery-west-day',math.pi,1.,-.2,False),('glass-pane-shifted-day',math.pi+math.pi/72,-1.,-2.65,False),('shanghai-tower-open-context-day',0,0,0,True)]
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else [q[0]for q in cases]
results=[]
for key,theta,radial,dy,upper in cases:
 if key not in keys:continue
 if upper:
  center=G['anchors']['shanghai_tower_center']['localXZ'];C=np.array([center[0]-40.,546.+2.56+1.65,center[1]-12.]);fw=np.array([-1.,-.18,-.2]);fw/=np.linalg.norm(fw)
 else:
  C=np.array([axis[0]+r*math.cos(theta),floor+1.65,axis[1]+r*math.sin(theta)]);fw=np.array([radial*math.cos(theta),dy,radial*math.sin(theta)]);fw/=np.linalg.norm(fw)
 cam=s.camera;cam.location=world(C);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(78)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;bpy.context.view_layer.update()
 f=out/(key+'.png');s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
 q={'case':key,'actual':True,'cameraWorldM':C.tolist(),'samePriorGalleryCamera':key in ('glass-down-west-day','gallery-west-day'),'newMappedBuildingCount':T['newBuildings'],'seconds':time.time()-t,'limits':'Physical actual broad mapped city context, heights and materials partly inferred; source RGB 10m broad ground; gallery detail approximate. Shanghai Tower view is open elevated context, not an interior model.'};(out/(key+'-report.json')).write_text(json.dumps(q,indent=2));results.append(q);print('1512 actual',q,flush=True)
(out/'report-1512-public.json').write_text(json.dumps(results,indent=2))
