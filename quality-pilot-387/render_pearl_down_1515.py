"""Elevated-only replacement test: reveal mapped land texture and replace
the warped street-view tower texture with OSM-informed physical shafts.
All heights for tower parts remain estimates; gallery prototypes only."""
import bpy,math,json,xml.etree.ElementTree as ET,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
p=Path.cwd()/'quality-pilot-387'
# Reuse same shared city and optical setup without modifying saved scene.
src=(p/'render_elevated_city_gallery_1512.py').read_text()
prefix,rest=src.split('cases=[',1)
exec(compile(prefix,'elevated_city','exec'))
out=d/'actual-1515';out.mkdir(exist_ok=True)
# Existing east land is 7cm above new satellite-backed land (audit 1514).
bpy.data.objects['mapped far east land actual bank'].hide_render=True
# Existing Pearl object is a street-view textured shell; downward
# observation experiment uses solid mapped parts instead.
bpy.data.objects['measured pearlLandmark'].hide_render=True
for o in bpy.data.objects:
 if o.name.startswith('Pearl support pier'):o.hide_render=True
# Part footprints from OSM; translate measured existing global axis to
# mean mapped centre of the three shafts, without claiming new origin.
geo=ET.parse(d.parent/'map/pearl-context.osm').getroot()
nds={q.get('id'):(float(q.get('lon')),float(q.get('lat'))) for q in geo.findall('node')}
ways={q.get('id'):q for q in geo.findall('way')}
def poly(id):
 q=ways[str(id)];v=np.array([nds[n.get('ref')]for n in q.findall('nd')]);v[:,0]=(v[:,0]-o0['lon'])*o0['metersPerDegLon'];v[:,1]=(o0['lat']-v[:,1])*o0['metersPerDegLat'];return v[:-1]
shafts=[poly(i) for i in range(520990194,520990197)]
center=np.mean([v.mean(0)for v in shafts],0);offset=axis-center
concrete=basic('1515 warm concrete shell',(.37,.36,.34),.83)
# Realistic material scale: regularly spaced horizontal construction
# joints inferred from reference, fine procedural concrete grain.
n=concrete.node_tree.nodes;l=concrete.node_tree.links;b=n.get('Principled BSDF')
g=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],sep.inputs[0]);joint=mathnode(n,l,'LESS_THAN',mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',sep.outputs['Z'],3.3)),.012);mx=n.new('ShaderNodeMixRGB');l.new(joint,mx.inputs[0]);mx.inputs[1].default_value=(.37,.36,.34,1);mx.inputs[2].default_value=(.24,.23,.22,1);l.new(mx.outputs[0],b.inputs['Base Color'])
noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=23;noise.inputs['Detail'].default_value=2;l.new(g.outputs['Position'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.18;bump.inputs['Distance'].default_value=.026;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
steel=basic('1515 silver metal sphere',(.44,.46,.48),.33,.53)
deck=basic('1515 service deck surface',(.18,.18,.17),.74)
glass=basic('1515 dark service windows',(.105,.075,.065),.25,.22)
base=floor-259.
def prism(v,low,high,name,topmat=None):
 v=np.asarray(v)+offset;A=[Vector((float(x),float(-z),low))for x,z in v];N=len(A);V=[tuple(q)for q in A]+[(q.x,q.y,high)for q in A];F=[];mi=[]
 for i in range(N):F.append((i,(i+1)%N,(i+1)%N+N,i+N));mi.append(0)
 for tr in tessellate_polygon([A]):
  ix=[int(q)if isinstance(q,int)else min(range(N),key=lambda j:(A[j]-q).length_squared)for q in tr];F.extend([tuple(ix[::-1]),tuple(i+N for i in ix)]);mi.extend([1,1])
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(V,[],F);mesh.update();mesh.materials.append(concrete if topmat is None else topmat);mesh.materials.append(deck);mesh.polygons.foreach_set('material_index',mi);o=bpy.data.objects.new(name,mesh);s.collection.objects.link(o);return o
for i,v in enumerate(shafts):prism(v,base,base+275.,f'1515 mapped concrete shaft {i}')
# Six mapped upper service platform polygons. Real photographed art
# includes metal rails and equipment; estimated dimensions, simple rail.
railsV=[];railsF=[]
for id in range(524195879,524195885):
 q=ways[str(id)];tag={a.get('k'):a.get('v')for a in q.findall('tag')};lo=base+float(tag['min_height']);hi=base+float(tag['height']);v=poly(id);prism(v,lo,hi,f'1515 mapped service deck {id}')
 # Thin vertically inset dark service band, approximate façade.
 cen=v.mean(0);prism(cen+.99*(v-cen),hi-2.6,hi-.9,f'1515 service band {id}',glass)
 # Rail around platform top, approximate section.
 vv=v+offset
 for i in range(len(vv)):
  a=np.array([vv[i,0],-vv[i,1],hi+1.05]);b0=np.array([vv[(i+1)%len(vv),0],-vv[(i+1)%len(vv),1],hi+1.05]);mid=(a+b0)/2;delta=b0-a;u=delta*.5;v0=np.array([-delta[1],delta[0],0.]);v0*=.0475/max(np.linalg.norm(v0),1e-6);w=np.array([0.,0.,.0475]);k=len(railsV);railsV.extend([tuple(mid+sx*u+sy*v0+sz*w)for sx,sy,sz in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]);railsF.extend([tuple(k+j for j in face)for face in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
me=bpy.data.meshes.new('1515 service rail batches');me.from_pydata(railsV,[],railsF);me.update();ob=bpy.data.objects.new('1515 service rails',me);s.collection.objects.link(ob);me.materials.append(steel);print('1515 shaft and decks built',flush=True)
# Lower sphere dimensions derived from OSM bounding ring; smooth
# ellipsoid approximates silver-clad tower sphere, not measured detail.
v=poly(524195885)+offset;cx,cz=v.mean(0);rx,rz=(v.max(0)-v.min(0))/2
bpy.ops.mesh.primitive_uv_sphere_add(segments=96,ring_count=48,radius=1,location=(cx,-cz,base+(72+120.9)/2));ob=bpy.context.object;ob.name='1515 inferred lower sphere';ob.scale=(rx,rz,(120.9-72)/2);ob.data.materials.append(steel)
for q in ob.data.polygons:q.use_smooth=True
# Same downward camera as CP737, plus later shifted pane.
s.cycles.samples=18;s.cycles.adaptive_threshold=.045
s.cycles.use_denoising=True
s.cycles.denoiser='OPENIMAGEDENOISE'
s.cycles.denoising_input_passes='RGB_ALBEDO_NORMAL'
cases=[('glass-down-west-day',math.pi,-1.,-2.65)]
results=[]
for key,theta,radial,dy in cases:
 C=np.array([axis[0]+r*math.cos(theta),floor+1.65,axis[1]+r*math.sin(theta)]);fw=np.array([radial*math.cos(theta),dy,radial*math.sin(theta)]);fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(78)/2));cam.data.clip_end=20000;bpy.context.view_layer.update()
 f=out/(key+'.png');s.render.filepath=str(f);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
 q={'case':key,'actual':True,'cameraWorldM':C.tolist(),'removedLegacyGround':'mapped far east land actual bank','shaftFootprints':3,'supportedServiceDeckPolygons':6,'osmAxisTranslationXZ':offset.tolist(),'seconds':time.time()-t,'limits':'Elevated-only test; map-part heights and gallery geometry estimated, not verified current exact match. Old scene not modified. Denoising enabled; compare structure rather than noise.'};results.append(q)
(out/'report-1515-public.json').write_text(json.dumps(results,indent=2))
