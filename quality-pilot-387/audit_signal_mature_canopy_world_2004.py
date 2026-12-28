"""Read-only source-supported tree candidate world bounds and sampled vertices
for visible mature frontage leaf objects; not inferred from similarly named
other capture cells. Used to bound multi-view silhouette reconstruction."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';S=bpy.context.scene;D=json.loads((R/'mature-landward-canopy-mismatch-private.json').read_text());names=['1675 observed mature roadside canopy hull foliage','1683 observed mature roadside canopy hull foliage','1676 inferred bounded lower mature canopy','1664 dense additional leaves within observed crowns','1650 five tree groups'];rows=[];samples={}
for j,name in enumerate(names):
 o=bpy.data.objects.get(name)
 if not o or o.type!='MESH':continue
 v=o.data.vertices;stride=max(1,len(v)//50000);p=np.array([o.matrix_world@v[k].co for k in range(0,len(v),stride)]);p=p[:,[0,2,1]];p[:,2]*=-1;box=np.array([o.matrix_world@Vector(x)for x in o.bound_box]);box=box[:,[0,2,1]];box[:,2]*=-1;rows.append({'name':name,'index':j,'vertices':len(v),'boundsMin':box.min(0).tolist(),'boundsMax':box.max(0).tolist(),'sampledVertices':len(p),'falseVisibleSourceRayCount':D['falseVisibleCanopy'].get(name,0)});samples[f'object{j}']=p
# Nearby inferred trunk names and exact root bounds help avoid unsupported
# free-floating crown geometry. Keep world coordinates private.
trunks=[]
for o in S.objects:
 if o.type!='MESH' or not any(k in o.name.lower()for k in ('inferred tree trunk','roadside trunk','mature trunk')):continue
 b=np.array([o.matrix_world@Vector(x)for x in o.bound_box]);b=b[:,[0,2,1]];b[:,2]*=-1;trunks.append({'name':o.name,'boundsMin':b.min(0).tolist(),'boundsMax':b.max(0).tolist()})
np.savez_compressed(R/'mature-landward-canopy-actual-world-samples-private.npz',**samples);(R/'mature-landward-canopy-actual-world-bounds-private.json').write_text(json.dumps({'objects':rows,'trunks':trunks},indent=2));print('actual mature object counts',[(r['name'],r['vertices'],r['sampledVertices'])for r in rows],flush=True)
