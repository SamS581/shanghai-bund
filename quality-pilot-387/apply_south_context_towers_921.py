"""Physical Waldorf and previously missing Union Friendship Tower.
Observed upper shape/source-anchored wall radiance, inferred entire rear
and lower blocks. No viewer-facing billboards. Fixed training source masks
only, dusk mode explicit. Day/night physically shaded estimates."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387/south-context-tower-914');W=json.load(open(p/'geometry-917-public.json'));U=json.load(open(p/'union-axes-919-public.json'));R=json.load(open(p/'union-roof-918-public.json'))
old=bpy.data.objects['solid building 378107180'];old.hide_render=True;assert bpy.data.objects.get('solid building 446933506') is not None
old['921 old visible']=True
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
def shader(name,col,rough,metal,sources,night=0):
 ma=bpy.data.materials.new('921 '+name);ma.use_nodes=True;nt=ma.node_tree;n=nt.nodes;l=nt.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 if night>0:
  v=n.new('ShaderNodeValue');v.name='921 inferred night window';v['nightWeight']=night;v.outputs[0].default_value=0.;bs.inputs['Emission Color'].default_value=(.95,.69,.36,1);l.new(v.outputs[0],bs.inputs['Emission Strength'])
 if not sources:return ma
 def op(name,a,b):
  j=n.new('ShaderNodeMath');j.operation=name
  for i,v in enumerate([a,b]):
   if isinstance(v,(int,float)):j.inputs[i].default_value=v
   else:l.new(v,j.inputs[i])
  return j.outputs[0]
 def vec(name,a,b=None):
  j=n.new('ShaderNodeVectorMath');j.operation=name;l.new(a,j.inputs[0])
  if b is not None:
   if isinstance(b,Vector):j.inputs[1].default_value=b
   else:l.new(b,j.inputs[1])
  return j.outputs['Value'] if name=='DOT_PRODUCT' else j.outputs[0]
 geo=n.new('ShaderNodeNewGeometry');prior=bs.outputs[0];sw=n.new('ShaderNodeValue');sw.name='921 fixed native dusk';sw.outputs[0].default_value=0.
 for q in sources:
  C=B(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);delta=vec('SUBTRACT',geo.outputs['Position'],C);X=vec('DOT_PRODUCT',delta,B(R[0]));Y=vec('DOT_PRODUCT',delta,B(R[1]));Z=vec('DOT_PRODUCT',delta,B(R[2]));den=op('MAXIMUM',Z,.01);uv=n.new('ShaderNodeCombineXYZ');f=q['focalPx'];iw,ih=q['imageSize'];l.new(op('ADD',.5,op('MULTIPLY',op('DIVIDE',X,den),f/iw)),uv.inputs[0]);l.new(op('SUBTRACT',.5,op('MULTIPLY',op('DIVIDE',Y,den),f/ih)),uv.inputs[1])
  tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(p/q['file']),check_existing=True);tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0]);facing=vec('DOT_PRODUCT',geo.outputs['True Normal'],vec('NORMALIZE',delta));gate=op('GREATER_THAN',op('MULTIPLY',facing,-1.),.15);w=op('MULTIPLY',op('MULTIPLY',tx.outputs['Alpha'],gate),sw.outputs[0]);em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prior=mix.outputs[0]
 l.new(prior,out.inputs['Surface']);return ma
def sources(file):
 rows={int(q['key'].split('-')[1]):q for q in json.load(open(p/file))}
 return [rows[k] for k in [199,260,220,244]]
ws=sources('native-sources-917-private.json');us=sources('union-native-920-private.json')
wm=shader('Waldorf warm grey stone',(.49,.44,.38),.70,.0,ws);wg=shader('Waldorf modeled dark hotel glazing',(.085,.13,.12),.31,.12,ws);wl=shader('Waldorf occupied windows',(.25,.24,.18),.32,.12,ws,.38);wr=shader('Waldorf roof stone',(.38,.35,.32),.75,0,ws)
um=shader('Union smoked glass',(.075,.103,.12),.26,.32,us);uc=shader('Union dark glazed panel',(.055,.071,.075),.38,.18,us);ul=shader('Union occupied offices',(.20,.23,.19),.31,.18,us,.32);ut=shader('Union aluminium corners',(.15,.16,.17),.44,.44,us);ur=shader('Union roof cap',(.092,.10,.11),.7,0,us)
V={};F={}
def batch(ma,vs,faces):
 key=ma.name;v=V.setdefault(key,[]);f=F.setdefault(key,[]);nn=len(v);v.extend(vs);f.extend([tuple(nn+x for x in q) for q in faces])
def solid(pos,ma,e0,e1,t0,t1,y0,y1):
 if e1<=e0 or t1<=t0 or y1<=y0:return
 vs=[pos(e,t,y) for y in [y0,y1] for e,t in [(e0,t0),(e1,t0),(e1,t1),(e0,t1)]];faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];batch(ma,vs,[q[::-1] for q in faces] if pos.flip else faces)
def mapper(C,A,B):
 C=np.array(C);A=np.array(A);B=np.array(B)
 def pos(e,t,y):
  v=C+e*A+t*B;return(float(v[0]),float(-v[1]),float(y))
 pos.flip=bool(np.linalg.det(np.stack([A,B],axis=1))>0)
 return pos
# Waldorf: measured north side corner and far side; long east front is
# perpendicular shape approximation with 23 storeys. 20 guest floors
# and 3 public levels stated by source architect.
wp=mapper(W['cornerXZ'],W['sideAxisXZ'],W['frontAxisXZ']);L=W['visibleSideWidthM'];T=W['inferredFrontLengthM'];base=-3.4;top=W['mainRoofY'];rng=np.random.default_rng(921)
solid(wp,wm,.15,L-.12,.15,T-.12,base,top)
solid(wp,wr,-.20,L+.20,-.20,T+.20,top-.24,top+.24)
# Visible front east face e=0; north face t=0. Actual aperture axes are
# approximate regular hotel facade based on source rows; true solid sills.
rows=20;lo=8.0;dy=(top-lo)/rows
for j in range(rows):
 a=lo+j*dy;b=a+dy
 for k in range(10):
  t0=(k+.20)*T/10;t1=(k+.80)*T/10;solid(wp,wl if rng.random()<.18 else wg,-.07,.025,t0,t1,a+.48,b-.35);solid(wp,wm,-.16,.025,t0-.08,t1+.08,a+.32,a+.50)
 for k in range(4):
  e0=(k+.30)*L/4;e1=(k+.71)*L/4;solid(wp,wl if rng.random()<.12 else wg,e0,e1,-.07,.025,a+.45,b-.42);solid(wp,wm,e0-.09,e1+.09,-.14,.025,a+.32,a+.48)
for t in np.linspace(.25,T-.25,11):solid(wp,wm,-.22,.02,t-.20,t+.20,lo,top)
for e in np.linspace(.25,L-.25,5):solid(wp,wm,e-.18,e+.18,-.22,.02,lo,top)
for y in [W['corniceY'],top-.35,lo-.05]:
 solid(wp,wm,-.27,.04,-.10,T+.14,y-.21,y+.18);solid(wp,wm,-.1,L+.1,-.27,.04,y-.21,y+.18)
solid(wp,wr,2.2,12.0,1.6,12.7,top,W['inferredRoofPavilionY'])
# Real visible roof sign carrier; actual source color only in dusk.
logo=np.array(W['logoWorldM']);T0=float((logo[[0,2]]-np.array(W['cornerXZ']))@np.array(W['frontAxisXZ']));solid(wp,wr,-.04,.75,T0-4.3,T0+4.3,top+.15,logo[1]+1.2)
# Union tower: OSM podium retained; add certified over-100m main mass.
# Actual cap corner and axes fitted. 28 upper floors; unseen main dimensions
# inferred 30m x 30m from photo silhouette and documented floor area.
A=np.array(U['leftAxisWorld'])[[0,2]];B0=np.array(U['rightAxisWorld'])[[0,2]];C=np.array(U['roofCornerWorldM'])[[0,2]];up=mapper(C,A,B0);top=float(U['roofCornerWorldM'][1]);main=float(U['mainRoofY']);aL=30.3;bL=30.0;capA,capB=U['capLengthsM']
solid(up,um,.04,aL,.04,bL,6.7,main)
# Main edges and cap. Aluminium corner pilasters are historically described.
for x,z in [(0,0),(aL-.24,0),(0,bL-.24),(aL-.24,bL-.24)]:
 solid(up,ut,x-.14,x+.35,z-.12,z+.35,6.7,main)
solid(up,ur,0,capA,0,capB,main,top);solid(up,ut,-.11,capA+.12,-.11,capB+.12,top-.16,top+.10)
# Narrow dark roof-mechanical louver panels. Solid strips rather than fake
# emissive window wallpaper; photo source contributes only supported color.
for i in range(10):
 x=.9+i*capA/10;solid(up,uc,x,x+.40,-.06,.05,main+1.2,top-.8)
for i in range(10):
 z=.9+i*capB/10;solid(up,uc,-.06,.05,z,z+.40,main+1.2,top-.8)
dy=(main-8.5)/28
for j in range(28):
 y=8.5+j*dy
 for t in range(12):
  a=t*aL/12+.12;b=(t+1)*aL/12-.12;solid(up,ul if rng.random()<.07 else um,a,b,-.075,.03,y+.20,y+dy-.20)
  a=t*bL/12+.12;b=(t+1)*bL/12-.12;solid(up,ul if rng.random()<.07 else um,-.075,.03,a,b,y+.20,y+dy-.20)
 solid(up,ut,-.12,aL+.10,-.10,.01,y-.065,y+.04);solid(up,ut,-.10,.01,-.12,bL+.10,y-.065,y+.04)
for key in V:
 me=bpy.data.meshes.new(key);me.from_pydata(V[key],[],F[key]);me.materials.append(bpy.data.materials[key]);me.update();ob=bpy.data.objects.new(key,me);bpy.context.collection.objects.link(ob);ob['921 candidate']=True
rep={'WaldorfReplacedGenericObject':old.name,'WaldorfMainRoofY':W['mainRoofY'],'UnionRetainedPodium':'solid building 446933506','UnionObservedRoofCornerY':top,'UnionMainBodyInferredLengthsM':[aL,bL],'physicalMeshBatches':len(V),'meshFaces':sum(len(f) for f in F.values()),'limits':'Actual source-supported roof features and fixed native masked texture. Inferred general tower dimensions and exact lower/rear geometry. No whole-photo holdout training; actual validation required.'};(p/'scene-921-public.json').write_text(json.dumps(rep,indent=2));print('921',rep,flush=True)
