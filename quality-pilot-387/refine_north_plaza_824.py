"""Source-derived terrace refinement: extend the straight visible stair
continuation a inferred continuation toward three independently triangulated terrace-lamp positions, add broad U-shaped side
guard supported by two measured near cap corners, remove duplicate
generic hedge only where it interpenetrates the new observed structure.
Some far extent remains inferred outside camera route.
"""
from pathlib import Path
import numpy as np,bpy,json,math,bmesh
p=Path.cwd()/'quality-pilot-387';d=p/'north-plaza-817';s=(p/'apply_north_plaza_stairs_819.py').read_text()
s=s.replace('nmin=-8.0;nmax=7.35','nmin=-26.4;nmax=7.35')
# Stage original geometry with conservative 5m extra continuation.
exec(compile(s,'north_plaza_819_extended','exec'))
# Reuse 819 materials and geometry helper, now with the measured outer
# side cap width ~1.1m from source corner triangulation.
V.clear();F.clear()
outer=nmax+1.05
box(side,west,last+.12,nmax+.28,outer,bottom-.24,deck-.015)
box(lip,west,last+.16,nmax+.20,outer+.06,deck-.065,deck+.01)
# Outer rail was already installed near nmax+.15; add the second handrail
# along the observed narrow near portion and its closed U-shaped return.
for a in np.arange(last-5.5,last+.05,1.1):
 beam(rail,W(a,outer-.13,deck+.01),W(a,outer-.13,deck+railH),.034)
for y in [deck+.28,deck+.54,deck+.79,deck+railH]:
 beam(cap if y>deck+1. else rail,W(last-5.6,outer-.13,y),W(last+.06,outer-.13,y),.035 if y>deck+1. else .022)
 beam(cap if y>deck+1. else rail,W(last+.06,nmax+.15,y),W(last+.06,outer-.13,y),.035 if y>deck+1. else .022)
# Source shows a separate black vertical-bar end guard; approximate with
# real solid tubing rather than a pasted bar pattern.
for b in np.linspace(nmax+.16,outer-.02,9):beam(rail,W(last+.16,b,bottom+.06),W(last+.16,b,deck-.03),.018)
for y in (bottom+.06,deck-.03):beam(rail,W(last+.16,nmax+.16,y),W(last+.16,outer-.02,y),.030)
for key,verts in V.items():
 me=bpy.data.meshes.new('824 '+key);me.from_pydata(verts,[],F[key]);me.update();o=bpy.data.objects.new('824 '+key,me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[key])
# Remove generic hedge leaf faces inside the actual stair / side retaining
# footprint. No changes beyond the observed near U corner. Retain all mesh
# faces outside the overlap and preserve material/UV indexing.
rows=[]
for name in ['continuous physical hedge north extension','measured hedge profile full route leaf extension','continuous measured-profile western retaining and planting ston']:
 o=bpy.data.objects.get(name)
 if o is None:continue
 me=o.data;M=o.matrix_world
 # Coarse world-space face centers first to avoid expensive all-vertex
 # bmesh traversal unless the known overlap is nonempty.
 c=np.array([M@f.center for f in me.polygons]);xz=np.stack([c[:,0],-c[:,1]],1);a=(xz-O)@E;b=(xz-O)@N
 take=(a>west-.15)&(a<last+.28)&(b>nmin-.1)&(b<outer+.15)&(c[:,2]>bottom-.13)
 ids=np.flatnonzero(take)
 if not len(ids):continue
 bm=bmesh.new();bm.from_mesh(me);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[int(i)] for i in ids],context='FACES');bm.to_mesh(me);bm.free();me.update()
 rows.append({'object':name,'removedIntersectingFaces':len(ids)})
# Elevate visible lamp pools slightly; measured intensity not available.
for la in bpy.data.lights:
 if la.name.startswith('819 physical stair warm pool'):la['dusk']=12.;la['night']=25.
report={'additionalNorthwardStairContinuationM':18.4,'newInferredDeckWidthM':nmax-nmin,'nearGuardWidthM':outer-nmax,'duplicateHedgeFaceRemoval':rows,'additionalGuardFaces':sum(len(v) for v in F.values()),'limits':'Extended deck and inferred straight stair continuation to the third measured lamp row station (26.4m north of central step light); exact far stair endpoint remains unknown. 1.05m guard width guided by measured two cap corners; profile and black end guard inferred. Generic hedge removed only in overlapping footprint. No walk expansion.'};(d/'refine-824-public.json').write_text(json.dumps(report,indent=2));print('824',report,flush=True)
