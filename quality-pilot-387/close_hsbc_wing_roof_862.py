"""The 851 candidate's upper wall was lowered without lowering the prior
wing cornice, producing a plainly unacceptable floating trim line.
Constrain the former original roof facade and generic supporting shell
to the same measured-plane parapet band, retaining the central dome.
The authored roof remains approximate; actual walking render required."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-native-drum-850'
r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));C=np.array(r['centerXZ']);ang=np.deg2rad(r['eastNormalAngleDeg']);E=Vector((np.cos(ang),-np.sin(ang),0));N=Vector((np.sin(ang),np.cos(ang),0));O=Vector((C[0],-C[1],0))
res=[]
# Both part3 (old visible long cornice) and generic shell (support behind
# new wall) can sit above reconstructed parapet. Preserve the central
# landmark and any true taller local roof mass behind the wing.
for name in ['landmark 178407325 part 3','solid building 178407325']:
 o=bpy.data.objects[name];M=o.matrix_world.copy();inv=M.inverted();v=[M@q.co for q in o.data.vertices];V=np.array(v);a=np.array([(q-O).dot(N) for q in v]);e=np.array([(q-O).dot(E) for q in v]);z=V[:,2];sel=(np.abs(a)>12.)&(z>25.50)&(z<30.0)
 # Part3 front cornice near authored facade. Generic support was already
 # recessed behind the rear wall; the old top roof must be brought below
 # new parapet for its whole broad east half, not left floating.
 if name.startswith('landmark'):sel&=(e>-6.)
 else:sel&=(e>-12.)
 before=z[sel].tolist()
 for idx in np.flatnonzero(sel):
  q=v[idx];q.z=25.44;o.data.vertices[int(idx)].co=inv@q
 o.data.update();res.append({'object':name,'verticesAdjusted':int(sel.sum()),'oldAdjustedHeightRangeM':[float(min(before)),float(max(before))] if before else None,'oldAlongRangeM':[float(a[sel].min()),float(a[sel].max())] if before else None})
assert sum(v['verticesAdjusted'] for v in res)>=4,res
# A shallow physical rear coping, hidden behind exact native face, prevents
# remaining alpha gaps exposing open sky up to the same parapet datum.
ma=bpy.data.materials.get('851 weathered limestone coping');assert ma
for i,(n0,n1) in enumerate([(-41.7,-12.0),(12.0,43.1)]):
 V=[]
 for z in [24.95,25.48]:
  for n,e in [(n0,-2.65),(n1,-2.65),(n1,.20),(n0,.20)]:V.append(tuple(O+N*n+E*e+Vector((0,0,z))))
 F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
 me=bpy.data.meshes.new(f'862 continuous wing closure {i}');me.from_pydata(V,[],F);me.materials.append(ma);o=bpy.data.objects.new(f'landmark 178407325 862 closed wing roof {i}',me);bpy.context.collection.objects.link(o);o.pass_index=6002
rep={'corrections':res,'physicalClosureStrips':2,'parapetHeightM':25.44,'limits':'Corrects duplicate floating cornice induced by 851 wing edit; conservative front roof edge only, original rear roof remains inferred. Verify actual rendering before selecting.'};(d/'roof-862-report-public.json').write_text(json.dumps(rep,indent=2));print('862',rep,flush=True)
