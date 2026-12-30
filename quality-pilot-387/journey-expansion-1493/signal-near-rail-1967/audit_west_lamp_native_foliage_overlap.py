"""Cache-only same source held vegetation pixel first-hit and known native
semantic object overlap; no lighting or scene mutation."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
D=json.load((P/'west-lamp-native-foliage-probes-frozen-private.json').open());C={q['row']:q for q in json.load((P/'west-no14-heritage-holdout-cameras-private.json').open())};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
def vis(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for a in c.children:r.update(vis(a,ok))
 return r
names=vis(s.collection);dep=bpy.context.evaluated_depsgraph_get()
def first(O,d,dist=140):
 O=Vector(O);d=Vector(d).normalized();remain=dist
 for _ in range(30):
  hit,loc,n,ix,o,M=s.ray_cast(dep,O,d,distance=remain)
  if not hit:return None
  if not o.hide_render and o.name in names:
   name=o.name.lower();mat=None
   if o.type=='MESH'and ix<len(o.data.polygons):
    k=o.data.polygons[ix].material_index
    if k<len(o.data.materials)and o.data.materials[k]:mat=o.data.materials[k].name
   veg=any(k in name for k in ('canopy','foliage','tree','shrub','leaf','hedge','planting','vegetation'))
   return dict(name=o.name,material=mat,point=list(loc),nativeVegetationNameGate=veg)
  delta=(loc-O).length+.03;O=loc+d*.03;remain-=delta
  if remain<=0:return None
 return None
out=[]
for q in D['views']:
 C0=C[q['row']];O=B@np.array(C0['cameraLocalM']);A=np.array(C0['nativeFrame']);hits=[]
 for x,y in q['pixels']:
  ray=np.array([(x+.5-C0['principal'][0])/C0['focal'],(y+.5-C0['principal'][1])/C0['focal'],1.])@A;hit=first(O,ray);hits.append(dict(pixel=[x,y],hit=hit))
 veg=sum(bool(p['hit']and p['hit']['nativeVegetationNameGate'])for p in hits);counts=dict(collections.Counter(p['hit']['name']if p['hit'] else 'miss'for p in hits))
 out.append(dict(row=q['row'],probes=len(hits),nativeVegetationHits=veg,fraction=veg/len(hits),hitObjects=counts,hits=hits));print(q['row'],veg,len(hits),counts,flush=True)
gate=D['gate'];passed=sum(a['fraction']>=gate['minimumNativeVegetationFraction']for a in out)>=gate['minViews']
(P/'west-lamp-native-foliage-overlap-audit-private.json').write_text(json.dumps(dict(views=out,passedNativeVegetationOverlap=passed,limits='Rendered-visible native object identity on frozen source vegetation held pixels. Name gate is conservative but any nearer different foliage is possible; no depth/lighting selection.'),indent=2));print('overlap pass',passed,flush=True)
