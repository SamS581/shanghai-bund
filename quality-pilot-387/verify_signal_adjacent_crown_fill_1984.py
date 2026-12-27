"""Re-open selected adjacent physical crown and bounded inferred fill.
Verify vertex/triangle counts and containment in respective source hulls."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
out={}
for kind,prefix,f in [('adjacent','1984 adjacent','adjacent-roadside-crown'),('fill','1984 fill','adjacent-roadside-crown-fill')]:
 H=np.load(O/(f+'-hull-private.npz'));rep=json.load(open(O/(f+'-render-public.json')));leaf=s.objects[prefix+' new source bounded curved leaf volume'];br=s.objects[prefix+' new hull connected branch network'];assert not leaf.hide_render and not br.hide_render and len(leaf.data.polygons)==rep['leafTriangles'] and len(br.data.polygons)==rep['branchQuads']
 a=np.array([leaf.matrix_world@v.co for v in leaf.data.vertices],np.float32);q=a[:,[0,2,1]]*np.array([1,1,-1]);bounds=np.array([H['points'].min(0)-.3,H['points'].max(0)+.3]);inside=np.all((q>=bounds[0])&(q<=bounds[1]),axis=1);assert inside.mean()>.999
 out[kind]={'leafTriangles':len(leaf.data.polygons),'branchQuads':len(br.data.polygons),'leafVertices':len(a),'withinExpandedHullBoundsFraction':float(inside.mean()),'geometrySHA256':hashlib.sha256(a.astype('<f4').tobytes()).hexdigest()}
trunk=s.objects['1984 adjacent inferred planted trunk and connected limbs'];assert not trunk.hide_render
deps=bpy.context.evaluated_depsgraph_get();audit=[]
for dx,dz in [(.30,0),(-.30,0),(0,.30),(0,-.30)]:
 hit,l,n,ix,o,ma=s.ray_cast(deps,Vector((210.5+dx,-575.5-dz,-3.)),Vector((0,0,-1)),distance=8)
 assert hit and n.z>.65
 m=o.evaluated_get(deps).data.materials[o.evaluated_get(deps).data.polygons[ix].material_index].name
 assert 'lower stone and city land'in m,(o.name,m)
 audit.append(o.name)
out['rootedTrunk']={'visible':True,'faces':len(trunk.data.polygons),'nonCarriagewaySupportChecks':len(audit)}
(O/'adjacent-roadside-crown-reopen-public.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
