"""Distant mapped physical Huangpu Park context, supporting the actual
memorial instead of leaving a stone structure visually floating by river.
Mapped land/wood/grass, source-conditioned inferred canopy geometry. No new
walkable region. Only candidate, must render independently."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/endpoint-surface-1052/north-park-1096';r=json.load(open(p/'geometry-1096-private.json'));rng=np.random.default_rng(1097);obs=[]
def mat(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=.88;return m
mats={'park':mat('1097 park estimated stone paving',(.24,.23,.21)),'grass':mat('1097 park grass',(.075,.115,.043)),'wood':mat('1097 park woodland soil',(.038,.041,.022))};bark=mat('1097 park bark',(.077,.050,.031));leaves=[mat('1097 canopy cluster '+str(i),q) for i,q in enumerate([(.031,.061,.021),(.047,.082,.026),(.065,.092,.031),(.082,.112,.034),(.033,.050,.019),(.08,.10,.04)])]
def clip(P,zlim):
 out=[]
 for a,b in zip(P,np.roll(P,-1,axis=0)):
  ina=a[1]<=zlim;inb=b[1]<=zlim
  if ina:out.append(a)
  if ina!=inb:out.append(a+(b-a)*(zlim-a[1])/(b[1]-a[1]))
 return np.asarray(out)
def grade(z):return -2.10+np.clip((-z-380)/130,0,1)*.45
def create(name,V,F,materials,mi=None):
 me=bpy.data.meshes.new(name);me.from_pydata(V.tolist() if isinstance(V,np.ndarray) else V,[],F.tolist() if isinstance(F,np.ndarray) else F);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);obs.append(o)
 for m in materials:me.materials.append(m)
 if mi is not None:me.polygons.foreach_set('material_index',mi)
 return o
for q in sorted(r['polygons'],key=lambda x:x['type']!='park'):
 P=np.array(q['xz']);P=P[:-1] if np.allclose(P[0],P[-1]) else P;P=clip(P,-380.)
 if len(P)<3:continue
 y=grade(P[:,1])+(.035 if q['type']!='park' else 0.);V=np.column_stack([P[:,0],-P[:,1],y]);N=len(V);F=[tuple(range(N))]
 if q['type']=='park':V=np.concatenate([V,np.column_stack([P[:,0],-P[:,1],np.full(N,-4.3)])]);F.extend([(j,(j+1)%N,(j+1)%N+N,j+N) for j in range(N)])
 create('1097 mapped '+q['type']+' '+q['id'],V,F,[mats[q['type']]])
V=[];F=[];MI=[];start=0;kept=0
for t in r['inferredTrees']:
 x,z=t['centerXZ'];
 if z>-382:continue
 kept+=1;base=grade(z);h=t['canopyTopY'];low=max(base+1.5,t['canopyBottomY']);rad=t['canopyRadiusM'];center=np.array([x,-z,(h+low)/2]);rz=max(1.8,(h-low)/2)
 # Distant physical branch/trunk and varied irregular clusters of leaves.
 bpy.ops.mesh.primitive_cone_add(vertices=9,radius1=.25,radius2=.085,depth=max(1.,low-base+1.1),location=(x,-z,base+(low-base+1.1)/2));o=bpy.context.object;o.name='1097 inferred park trunk '+str(kept);o.data.materials.append(bark);obs.append(o)
 K=1800;D=rng.normal(size=(K,3));D/=np.linalg.norm(D,axis=1,keepdims=True);R=rng.random(K)**.36;C=center+D*R[:,None]*[rad,rad*.85,rz];A=rng.normal(size=(K,3));A/=np.linalg.norm(A,axis=1,keepdims=True);B=rng.normal(size=(K,3));B-=A*(A*B).sum(1)[:,None];B/=np.linalg.norm(B,axis=1,keepdims=True);L=rng.uniform(.19,.37,K);A*=L[:,None]/2;B*=L[:,None]*rng.uniform(.55,.9,K)[:,None]/2;X=np.stack([C-A,C-B,C+A,C+B],1).reshape(-1,3);V.append(X);F.append(np.arange(start,start+4*K).reshape(-1,4));start+=4*K;MI.extend(rng.integers(0,len(leaves),K).tolist())
if V:create('1097 mapped woodland physical canopy clusters',np.concatenate(V),np.concatenate(F),leaves,MI)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for o in obs:o.hide_render=mode!='dusk'
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1097-public.json').write_text(json.dumps({'mappedParkObjects':sum(o.name.startswith('1097 mapped') for o in obs),'inferredTreeCenters':kept,'leafClusterQuads':len(MI),'limits':'Mapped public park footprint clipped beyond visual deck, inferred continuous terrain and source-conditioned distant tree geometry. Dusk candidate only, no navigation change.'},indent=2));print('1097',len(obs),kept,len(MI),flush=True)
