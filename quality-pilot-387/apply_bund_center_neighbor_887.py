"""Reduce a severely sky-contradicting mapped block and add upper green
glazed corner/roof geometry from source triangulation. The old mapped base
and material retained, inferred upper volume separate. Do not select until
training attribution plus independent renders agree."""
import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387/bund-center-871');r=json.load(open(p/'neighbor-fit-886-public.json'));T=r['tracks'];assert T['frontCornerUpperGlass']['accepted'] and T['frontCornerLowerGlass']['accepted']
o=bpy.data.objects[r['genericObject']];M=o.matrix_world.copy();inv=M.inverted();V=np.array([M@v.co for v in o.data.vertices]);lo,old=float(V[:,2].min()),float(V[:,2].max())
# Lower wing height inferred from actual visible roof relative to measured
# glass top; not a replacement for a full height survey.
baseTop=51.8;assert old>100 and r['conservativeUpperRoofCapM']<80
for v in o.data.vertices:
 q=M@v.co;q.z=lo+(q.z-lo)*(baseTop-lo)/(old-lo);v.co=inv@q
o.data.update()
C=np.array(T['frontCornerUpperGlass']['worldM']);C0=C[[0,2]]
# Approximate side endpoints provide orientation only: reject as metric
# controls, use rounded 18/15m dimensions within mapped building region.
N=np.array([.23,.973]);N/=np.linalg.norm(N);W=np.array([-N[1],N[0]])
def B(e,t,h):
 xz=C0+e*W+t*N;return (float(xz[0]),float(-xz[1]),float(h))
mats=[]
def mat(name,col,rough,metal=0.):
 m=bpy.data.materials.new('887 '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal;mats.append(m);return m
stone=mat('warm grey limestone',(.42,.39,.36),.74);glass=mat('muted green glazing',(.23,.37,.34),.26,.24);sideglass=mat('pale reflected glass',(.43,.53,.43),.23,.22);dark=mat('roof dark grey panels',(.16,.17,.17),.68);trim=mat('green bronze mullions',(.13,.18,.15),.42,.3);ma=bpy.data.materials.get('context masonry with modeled window relief') or stone
objects=[]
def box(name,e0,e1,t0,t1,y0,y1,mat):
 V=[B(e,t,y) for y in [y0,y1] for e,t in [(e0,t0),(e1,t0),(e1,t1),(e0,t1)]];F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
 me=bpy.data.meshes.new('887 '+name);me.from_pydata(V,[],F);me.materials.append(mat);ob=bpy.data.objects.new('887 '+name,me);bpy.context.collection.objects.link(ob);objects.append(ob.name)
# The front glass corner is measured. Upper block dimensions/hidden wall inferred.
g0=float(T['frontCornerLowerGlass']['worldM'][1]);g1=float(C[1]);upper=float(r['conservativeUpperRoofCapM'])
box('upper stone tower support',0,16,0,18,baseTop-.05,g0,stone)
box('distinct green glass upper belt',0,16,0,18,g0,g1,glass)
box('green belt stone lower sill',-.25,16.25,-.25,18.25,g0-.26,g0+.25,stone)
box('green belt stone upper cornice',-.45,16.45,-.45,18.45,g1-.12,g1+.44,stone)
# Narrow vertical mullions on both visible faces as separate real geometry.
for i in range(9):
 x=16*i/8;box('side vertical mullion '+str(i),x-.08,x+.08,-.09,.09,g0+.25,g1-.1,trim)
for i in range(10):
 x=18*i/9;box('front vertical mullion '+str(i),-.10,.10,x-.08,x+.08,g0+.25,g1-.1,trim)
box('upper roof tier mass',.6,15.4,.6,17.4,g1+.44,upper-2.1,stone)
box('upper roof cap',.35,15.65,.35,17.65,upper-2.1,upper-1.75,dark)
for i,(e,t) in enumerate([(2.,2.),(13.,15.)]):
 box('roof corner pavilion '+str(i),e-1.,e+1.,t-1.,t+1.,upper-1.75,upper,stone)
rep={'object':o.name,'oldTopM':old,'newLowerWingTopM':baseTop,'newUpperRoofTopM':upper,'measuredGlassCornerUpperY':g1,'measuredGlassCornerLowerY':g0,'newPhysicalObjects':len(objects),'limits':'Measured upper/lower corner track, source sky contradictions guide upper cap. Side footprint, stepped roof & lower wing heights approximate. Actual whole-photo validation required.'};(p/'neighbor-scene-887-public.json').write_text(json.dumps(rep,indent=2));print('887',rep,flush=True)
