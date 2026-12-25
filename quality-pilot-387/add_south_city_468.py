"""Real southern OSM footprints and attributed height candidates with actual
water polygon ground strips. Preserve all previous scene IDs/materials.
Southern materials separate for additional mode-specific source projection."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'osm-south-466/buildings-466.json'));names=['context masonry with modeled window relief','context glass curtainwall']
missing=[n for n in names if bpy.data.materials.get(n) is None]
if missing:
 with bpy.data.libraries.load(str(p/'quality-pilot-442-height-candidate.blend'),link=False) as (source,target):
  assert all(n in source.materials for n in missing);target.materials=missing
historic=bpy.data.materials[names[0]];modern=bpy.data.materials[names[1]];mats={}
for mode,mat in [('historic',historic),('modern',modern)]:
 a=mat.copy();a.name='southern physical '+mode;a.use_fake_user=True;mats[mode]=a
rows=[]
for idx,b in enumerate(D['buildings'],4001):
 ring=b['ring'];h=float(b['height']);N=len(ring)
 if N<3 or h<1:continue
 key='solid south context '+b['id'];bottom=-3.4;top=bottom+h;P=[];F=[];UV=[]
 for i,(x,z) in enumerate(ring):
  q,r=ring[(i+1)%N];L=math.hypot(q-x,r-z);k=len(P);P.extend([(x,-z,bottom),(q,-r,bottom),(q,-r,top),(x,-z,top)]);F.append((k,k+1,k+2,k+3));UV.extend([(0,0),(L/3.1,0),(L/3.1,h/3.4),(0,h/3.4)])
 k=len(P);P.extend([(x,-z,top) for x,z in ring]);UV.extend([(x/3.1,z/3.1) for x,z in ring]);F.append(tuple(range(k,k+N)))
 m=bpy.data.meshes.new(key);m.from_pydata(P,[],F);m.update();o=bpy.data.objects.new(key,m);bpy.context.collection.objects.link(o);m.materials.append(mats['modern' if h>35 else 'historic']);o.pass_index=idx;u=m.uv_layers.new(name='UVMap');ii=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',ii);u.data.foreach_set('uv',np.asarray(UV,'f4')[ii].ravel());rows.append({'objectName':key,'index':idx})
P=[];F=[];UV=[]
for x0,z0,x1,z1 in D['landRectangles']:
 k=len(P);P.extend([(x0,-z0,-3.41),(x1,-z0,-3.41),(x1,-z1,-3.41),(x0,-z1,-3.41)]);F.append((k,k+1,k+2,k+3));UV.extend([(x0/4,z0/4),(x1/4,z0/4),(x1/4,z1/4),(x0/4,z1/4)])
m=bpy.data.meshes.new('Southern land exact-water-mask approximation');m.from_pydata(P,[],F);m.update();o=bpy.data.objects.new('Southern land from actual map',m);bpy.context.collection.objects.link(o);ma=bpy.data.materials.get('approximate Pudong hinterland ground');m.materials.append(ma);u=m.uv_layers.new(name='UVMap');ii=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',ii);u.data.foreach_set('uv',np.asarray(UV,'f4')[ii].ravel())
report={'newSolidBuildings':len(rows),'newLandQuads':len(F),'heightSourceCounts':D['report']['heightSourceCounts'],'limits':'Actual OSM footprints and source-attributed heights, estimated massing/materials. Land approximate at 5m grid using actual water polygon, no false claim of complete survey.'};(p/'osm-south-466/scene-468-report.json').write_text(json.dumps(report,indent=2));(p/'osm-south-466/object-indices.json').write_text(json.dumps(rows,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-468-south-geometry-candidate.blend'))
