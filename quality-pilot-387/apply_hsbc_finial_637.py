"""Complete actual measured HSBC lantern pedestal, mast and five-point
finial silhouette, replacing truncated original mast. Shapes from real
training photo outlines; solid geometry, no rendered photo billboard."""
import bpy,bmesh,numpy as np,math,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-dome-native-622';r=json.load(open(p/'hsbc-dome-619/finial-fit-633-private.json'));ring=json.load(open(p/'hsbc-dome-619/lantern-ring-fit-621-private.json'));cx,cz=r['centerXZ'];lo=r['pedestalBottomY'];hi=r['pedestalTopY'];star=r['starCenterY']
for part in [8,9]:
 o=bpy.data.objects.get(f'landmark 178407325 part {part}')
 if o:o.hide_render=True;o.hide_viewport=True
# Remove remaining original mast/decorative pole fragments in part3 only.
removed=[];o=bpy.data.objects.get('landmark 178407325 part 3')
if o:
 M=o.matrix_world;bm=bmesh.new();bm.from_mesh(o.data);bad=[]
 for f in bm.faces:
  V=np.array([M@v.co for v in f.verts]);c=V.mean(0)
  if V[:,2].min()>ring['ringHeightM']+.15 and np.linalg.norm(c[:2]-np.array([cx,-cz]))<2.0:bad.append(f)
 bmesh.ops.delete(bm,geom=bad,context='FACES');bm.to_mesh(o.data);bm.free();o.data.update();removed.append(len(bad))
def B(v):return (float(v[0]),float(-v[2]),float(v[1]))
def material(name,col,rough):
 m=bpy.data.materials.new('637 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough
 return m
stone=material('faceted lantern stone',(.225,.209,.173),.80);metal=material('dark aged finial metal',(.095,.085,.062),.56)
def mesh(name,V,F,ma,smooth=False):
 me=bpy.data.meshes.new(name);me.from_pydata([B(v) for v in V],[],F);me.update();o=bpy.data.objects.new('landmark 178407325 part 637 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(ma);o.pass_index=6002
 for poly in me.polygons:poly.use_smooth=smooth
 return o
def lathe(name,profile,ma,K,angle=0,smooth=False):
 V=[];F=[]
 for y,r in profile:
  for i in range(K):
   a=2*math.pi*i/K+angle;V.append((cx+r*math.cos(a),y,cz+r*math.sin(a)))
 for j in range(len(profile)-1):
  for i in range(K):
   k=(i+1)%K;F.append((j*K+i,(j+1)*K+i,(j+1)*K+k,j*K+k))
 return mesh(name,V,F,ma,smooth)
# Real photo shows a reduced faceted upright pedestal above the thin canopy.
# Connect fitted pedestal base to measured ring top with small stepped foot.
lathe('pedestal connecting foot',[(ring['ringHeightM']+.36,.92),(lo-.15,.92),(lo,.78)],stone,8,math.pi/8)
lathe('measured stone finial pedestal',[(lo,.83),(lo+.18,.83),(hi-.42,.78),(hi-.22,.64),(hi,.18)],stone,8,math.pi/8)
lathe('measured star mast',[(hi-.03,.14),(hi+.22,.12),(star-.52,.082),(star-.10,.075)],metal,24,smooth=True)
# Star is solid dark metal with subtle thickness; orientation perpendicular
# to the riverward viewpoint, no camera tracking and no billboard.
rad=.61;coords=[]
for j in range(10):
 a=math.pi/2+j*math.pi/5;rr=rad*(1.0 if j%2==0 else .382);coords.append((rr*math.cos(a),rr*math.sin(a)))
V=[]
for e in [-.045,.045]:
 for u,v in coords:V.append((cx+e,star+v,cz+u))
F=[tuple(reversed(range(10))),tuple(range(10,20))]
for i in range(10):
 j=(i+1)%10;F.append((i,j,j+10,i+10))
mesh('solid five point star finial',V,F,metal)
rep={'centerXZ':r['centerXZ'],'pedestalBottomY':lo,'pedestalTopY':hi,'starCenterY':star,'actualHeightFitMedianLOOPx':r['medianLeaveOneCameraOutPx'],'starRadiusEstimatedM':rad,'removedOldFaces':removed,'limits':'Measured fixed upright finial heights, modeled octagonal stone pedestal and actual star outline. Actual reserved dusk/day renders needed.'};(d/'finial-scene-report-637-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-638-architecture-podium-finial-candidate.blend'))
