"""Physically modeled plant cover, larger roadside botanical instances and
anonymous crowd from measured density bands. No reconstruction of individual
visitors; foliage positions are photo-guided analogues, not surveys."""
import bpy,json,math,numpy as np,random
from pathlib import Path
from mathutils import Vector
root=Path.cwd();out=root/'quality-pilot-387';m=json.load(open(root/'release382/Full-scene/scene-manifest.json'));route=json.load(open(root/'bund-repo/data/reconstruction/mapillary-route-490.json'));rng=np.random.default_rng(393)
path=sorted([(q[2],q[0]) for q in m['splat']['routePointsM']]);wn=sorted(m['westBorder']['nodes'],key=lambda q:q['zM'])
def interp(a,z):return float(np.interp(z,[q[0] for q in a],[q[1] for q in a]))
def cx(z):return interp(path,z)
def prof(key,z):return interp([(q['zM'],q[key]) for q in wn],z)
def wx(z):return cx(z)+prof('smoothOffsetM',z)
def gy(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
def edge(z):
 for key,check in [('railNorthExtension',lambda z,n:z<n[-1]['zM']),('railExtension',lambda z,n:z>12)]:
  nodes=route.get(key,{}).get('nodes',[])
  if nodes and check(z,nodes):e=cx(z)+max(3.5,interp([(q['zM'],q['offsetM']) for q in nodes],z));break
 else:
  t=np.clip((-z-58)/14,0,1);t=t*t*(3-2*t);e=(11.8+(z+63.9)*.045)*(1-t)+(route['rail']['xAtZMinus64']+route['rail']['dxDz']*(z+64))*t
 for q in [m['railDetail']]+[{**m['railDetail'],**q,'segments':[]} for q in m['railDetail'].get('segments',[])]:
  l,h=q['rangeZ'];b=q.get('blendM',1)
  if l-b<=z<=h+b:
   t=(z-l+b)/b if z<l else (h+b-z)/b if z>h else 1;t=np.clip(t,0,1);t=t*t*(3-2*t);return e*(1-t)+interp(q['curve'],z)*t
 return float(e)
def B(p):return (float(p[0]),float(-p[2]),float(p[1]))
def new_instance(name,src,pos,scale,yaw):
 o=bpy.data.objects.new(name,None);bpy.context.collection.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=src;o.location=B(pos);o.scale=scale;o.rotation_euler[2]=yaw;return o
# Local synthetic crowd, derived from measured density and transverse histogram.
old=[o for o in bpy.data.objects if o.name.startswith('synthetic visitor') and o.instance_collection]
templates={o.instance_collection.name:(o.instance_collection,float(o.scale[0])) for o in old}
for o in old:bpy.data.objects.remove(o,do_unlink=True)
templates=list(templates.values());positions=[];bands=[]
for q in m['crowd']['densityBands']:
 lo,hi=q['zStartM'],q['zEndM'];n=round((hi-lo)*q['conservativeDensityPerM']*1.2);counts=0
 for i in range(n):
  for tries in range(25):
   z=rng.uniform(lo+.25,hi-.25);k=rng.choice(len(q['fractionByBin']),p=np.asarray(q['fractionByBin'])/sum(q['fractionByBin']));a,b=q['transverseBinsM'][k:k+2];x=np.clip(cx(z)+rng.uniform(a,b),wx(z)+1.2,edge(z)-.7)
   if edge(z)-wx(z)<3 or any((x-x0)**2+(z-z0)**2<.67**2 for x0,z0 in positions):continue
   # Keep a comfortable clear survey camera radius; not a held-out likeness.
   if (x-56.8)**2+(z-233.4)**2<1.4**2:continue
   positions.append((float(x),float(z)));counts+=1;co,sc=templates[int(rng.integers(len(templates)))];h=float(sc*rng.uniform(.88,1.12));ori=float(rng.choice([0.,math.pi,-math.pi/2],p=[.37,.37,.26])+rng.normal(0,.35));o=new_instance('synthetic visitor density',co,(x,gy(x,z)+.012,z),(h,h,h),ori);o.hide_render=True;break
 bands.append({'rangeZ':[lo,hi],'count':counts})
# Photo-guided lower street canopy. Keep locations estimated, avoid crossing rail.
trees=[o for o in bpy.data.objects if o.name.startswith('roadside botanical tree') and o.instance_collection];co=trees[0].instance_collection
for o in trees:
 z=-o.location.y;factor=float(rng.uniform(1.18,1.48));o.scale*=factor
newtrees=0
for z in np.arange(83,293,7.8):
 # Trees form an irregular second row; leave the active plaza opening wide.
 if 208<z<245 and rng.random()<.76:continue
 z+=rng.uniform(-1.5,1.5);x=wx(z)-rng.uniform(9,13);base=gy(wx(z),z)-prof('smoothDropM',z)-.12;s=float(rng.uniform(1.0,1.6));new_instance('roadside botanical tree deeper row',co,(x,base,z),(s,s,s),float(rng.uniform(0,2*math.pi)));newtrees+=1
# Real leaf-sized mesh surfaces over the measured hedge skin near pilot.
# Elliptical curved leaves, not an image panel. Clip to planted volume.
P=[];F=[];colors=[];leafcount=0
materials=[]
for i,col in enumerate([(0.018,.043,.007),(0.027,.062,.011),(.034,.08,.014),(.043,.095,.018),(.023,.056,.018),(.055,.11,.027)]):
 ma=bpy.data.materials.new('evergreen waxy analog %d'%i);ma.use_nodes=True;bs=ma.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=.46;bs.inputs['Subsurface Weight'].default_value=.018;materials.append(ma)
def leaf(center,normal):
 global leafcount
 # local orthonormal basis in world XYZ [east,elevation,south].
 n=np.asarray(normal,dtype='f8');n/=np.linalg.norm(n);v=np.cross(n,[0,0,1] if abs(n[2])<.8 else [0,1,0]);v/=np.linalg.norm(v);t=np.cross(n,v);ang=rng.uniform(0,2*math.pi);a=v*math.cos(ang)+t*math.sin(ang);b=np.cross(n,a);L=rng.uniform(.045,.085);W=L*rng.uniform(.38,.70);c=np.asarray(center)
 pts=[c-a*L*.5,c-a*L*.20+b*W*.5,c+a*L*.22+b*W*.45,c+a*L*.5,c+a*L*.22-b*W*.45,c-a*L*.20-b*W*.5,c+n*L*.12]
 k=len(P);P.extend([B(p) for p in pts]);F.extend([(k+i,k+(i+1)%6,k+6) for i in range(6)]);colors.extend([int(rng.integers(len(materials)))]*6);leafcount+=1
for z0 in np.arange(170,281,.065):
 w=wx(z0);y=gy(w,z0);h=prof('smoothTopHeightM',z0)
 for x0 in np.arange(w-1.48,w-.29,.065):
  z=z0+rng.uniform(-.026,.026);x=x0+rng.uniform(-.025,.025);yy=y+h-.045+rng.uniform(-.035,.05);leaf((x,yy,z),(rng.uniform(-.8,.8),1,rng.uniform(-.8,.8)))
 for h0 in np.arange(.30,max(.32,h-.025),.065):
  z=z0+rng.uniform(-.025,.025);yy=y+h0+rng.uniform(-.028,.028);x=w-.30+rng.uniform(-.045,.04);leaf((x,yy,z),(1,rng.uniform(-.8,.8),rng.uniform(-.8,.8)))
a=bpy.data.meshes.new('hedge true leaf geometry');a.from_pydata(P,[],F);a.update();o=bpy.data.objects.new('measured hedge profile leaf layer',a);bpy.context.collection.objects.link(o)
for ma in materials:a.materials.append(ma)
a.polygons.foreach_set('material_index',np.asarray(colors,'i4'))
# Keep optional synthetic crowd hidden at load, enabled for walking scenes.
report={'syntheticVisitors':len(positions),'sourceDensity':'Mapillary route independently estimated conservative density and transverse histograms; 1.2x visual population factor; anonymous generic positions','bandCounts':bands,'largerExistingTrees':len(trees),'newEstimatedTreeInstances':newtrees,'foliageSource':'Poly Haven CC0 analog tree/shrub asset plus procedural clipped evergreen leaf surface','actualModeledLeaves':leafcount,'leafTriangles':len(F),'rangeZ':[170,281],'limits':'Crowd static and synthetic, not real people or measured positions; tree positions and leaf morphology approximate. Conservative measured border profile retained.'}
(out/'population-393-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'quality-pilot-393-populated.blend'))
# Optional render: west/east translated views from existing benchmark.
s=(out/'render_benchmark.py').read_text().replace("name=f'final-","name=f'populated393-").replace('benchmark-render-report.json','benchmark-populated393-report.json').replace('768,48','768,40')
exec(compile(s,str(out/'render_benchmark.py'),'exec'))
