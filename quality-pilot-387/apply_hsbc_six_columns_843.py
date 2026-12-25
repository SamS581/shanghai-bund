"""Six-shaft HSBC colonnade candidate from two real frontal photos.
Preserve actual depth/height evidence where possible; use existing modeled
stone components, narrowing each shaft and paired base/capital. The old
four-shaft radiance maps are not reused on the new axes."""
import bpy,numpy as np,json,re
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-native-day-838'
f=json.load(open(d/'six-shaft-842-report.json'));r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));z=json.load(open(p/'hsbc-front-646/column-radius-fit-648-private.json'))
C=np.array(r['centerXZ']);ang=np.deg2rad(r['eastNormalAngleDeg']);O=Vector((C[0],-C[1],0));E=Vector((np.cos(ang),-np.sin(ang),0));N=Vector((np.sin(ang),np.cos(ang),0));diam=f['approximateDiameterM'];scale=diam/(2*z['commonRadiusM'])
types=['column square plinth','column molded base','actual measured 24-flute shaft','capital neck and modeled Corint','capital square abacus']
old=[o for o in bpy.data.objects if o.name.startswith('landmark 178407325 part 650 ') and any(x in o.name for x in types)]
assert len(old)==20,len(old)
report=[]
for typ in types:
 source=[o for o in old if typ in o.name];assert len(source)==4,(typ,len(source));o=min(source,key=lambda ob: float(np.mean([(ob.matrix_world@v.co-O).dot(N) for v in ob.data.vertices])));M=o.matrix_world.copy()
 V=[M@v.co for v in o.data.vertices];nold=float(np.mean([(v-O).dot(N) for v in V]));eold=float(np.mean([(v-O).dot(E) for v in V]))
 # Actual base and cap are gently narrower than old over-wide geometry.
 for i,nnew in enumerate(f['sixShaftCentersAlongM']):
  obj=o.copy();obj.data=o.data.copy();obj.name='landmark 178407325 843 '+str(types.index(typ))+' shaft '+str(i);bpy.context.collection.objects.link(obj);inv=obj.matrix_world.inverted()
  for v,q in zip(obj.data.vertices,V):
   en=(q-O).dot(E);nn=(q-O).dot(N);out=q+E*((en-eold)*(scale-1))+N*(float(nnew)+(nn-nold)*scale-nn)
   v.co=inv@out
  if 'shaft' in typ:
   stone=bpy.data.materials.get('650 actual portico limestone')
   assert stone is not None
   obj.data.materials.clear();obj.data.materials.append(stone)
  obj.data.update();obj.hide_render=False;obj.hide_viewport=False
  report.append({'name':obj.name,'axisAlongM':nnew,'widthScale':scale})
for o in old:o.hide_render=True;o.hide_viewport=True
(d/'scene-843-report.json').write_text(json.dumps({'oldComponentsHidden':len(old),'newComponents':len(report),'shaftCount':6,'shaftDiameterM':diam,'pairedCenterSpacingM':f['pairSeparationM'],'limits':f['limits'],'components':report},indent=2))
print('843 replaced four incorrect wide shafts with six observed narrower shafts',len(report),flush=True)
