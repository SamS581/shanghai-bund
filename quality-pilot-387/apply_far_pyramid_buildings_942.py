"""Physically anchored two distant Puxi landmarks absent from old 500m
context. Real mapped footprints, fitted roof apexes and shapes, photo-backed
dusk upper facades. Lower floor profiles and alternate mode illumination
are inferred. No billboard or view-centered shell."""
import bpy,math,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387/west-far-towers-937');R=json.load(open(p/'far-roof-volumes-940-public.json'))['towers'];S=json.load(open(p/'native-941-private.json'))
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
def shader(name,col,rough,metal,sources,night=0.):
 ma=bpy.data.materials.new('942 '+name);ma.use_nodes=True;nt=ma.node_tree;n=nt.nodes;l=nt.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 v=n.new('ShaderNodeValue');v.name='942 physical inferred night';v['weight']=night;v.outputs[0].default_value=0.;bs.inputs['Emission Color'].default_value=(.78,.65,.44,1);l.new(v.outputs[0],bs.inputs['Emission Strength'])
 if not sources:return ma
 def op(opr,a,b):
  j=n.new('ShaderNodeMath');j.operation=opr
  for i,q in enumerate([a,b]):
   if isinstance(q,(int,float)):j.inputs[i].default_value=float(q)
   else:l.new(q,j.inputs[i])
  return j.outputs[0]
 def vec(opr,a,b=None):
  j=n.new('ShaderNodeVectorMath');j.operation=opr;l.new(a,j.inputs[0])
  if b is not None:
   if isinstance(b,Vector):j.inputs[1].default_value=b
   else:l.new(b,j.inputs[1])
  return j.outputs['Value'] if opr=='DOT_PRODUCT' else j.outputs[0]
 geo=n.new('ShaderNodeNewGeometry');prior=bs.outputs[0];sw=n.new('ShaderNodeValue');sw.name='942 fixed native dusk';sw.outputs[0].default_value=0.
 for q in sources:
  C=B(q['cameraWorldM']);mat=np.array(q['rotationWorldToCamera']);delta=vec('SUBTRACT',geo.outputs['Position'],C);X=vec('DOT_PRODUCT',delta,B(mat[0]));Y=vec('DOT_PRODUCT',delta,B(mat[1]));Z=vec('DOT_PRODUCT',delta,B(mat[2]));den=op('MAXIMUM',Z,.01);uv=n.new('ShaderNodeCombineXYZ');f=q['focalPx'];iw,ih=q['imageSize']
  l.new(op('ADD',.5,op('MULTIPLY',op('DIVIDE',X,den),f/iw)),uv.inputs[0]);l.new(op('SUBTRACT',.5,op('MULTIPLY',op('DIVIDE',Y,den),f/ih)),uv.inputs[1])
  tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(p/q['file']),check_existing=True);tx.extension='CLIP';l.new(uv.outputs[0],tx.inputs[0]);g=op('GREATER_THAN',op('MULTIPLY',vec('DOT_PRODUCT',geo.outputs['True Normal'],vec('NORMALIZE',delta)),-1.),.18)
  w=op('MULTIPLY',op('MULTIPLY',tx.outputs['Alpha'],g),sw.outputs[0]);em=n.new('ShaderNodeEmission');l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prior=mix.outputs[0]
 l.new(prior,out.inputs['Surface']);return ma
V={};F={}
def poly(m,pts):
 v=V.setdefault(m.name,[]);f=F.setdefault(m.name,[]);j=len(v);v.extend([tuple(B(x)) for x in pts]);f.append(tuple(range(j,j+len(pts))))
def wall(ma,a,b,y0,y1):
 poly(ma,[(a[0],y0,a[1]),(b[0],y0,b[1]),(b[0],y1,b[1]),(a[0],y1,a[1])])
def ring(m,P,y0,y1):
 for i,a in enumerate(P):wall(m,a,P[(i+1)%len(P)],y0,y1)
def signed(P):return np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1))
for name,r in R.items():
 # Do not duplicate an existing city object. The measured towers lie
 # west of the prior modeled extent, and their official OSM IDs are absent.
 assert bpy.data.objects.get('solid building '+str(r['osmWay'])) is None
 P=np.array(r['mainBodyFootprintXZ']);Q=np.array(r['roofBaseCornersWorldM']);apex=np.array(r['apexWorldM'])
 # In route XZ, positive polygon signed area results in reversed Blender XY;
 # choose clockwise route so exterior normals of the wall sequence face out.
 if signed(P)>0:P=P[::-1]
 if signed(Q[:,[0,2]])>0:Q=Q[::-1]
 roofY=float(Q[0,1]);bodyY=r['inferredMainBodyRoofY'];C=P.mean(0);src=S[name]
 st=shader(name+' stone spandrels',(.49,.42,.34) if name=='gold' else (.29,.34,.36),.7,0,src)
 gl=shader(name+' colored glass',(.22,.24,.25) if name=='gold' else (.08,.19,.22),.31,.17,src)
 lit=shader(name+' lit office panels',(.42,.39,.29),.37,.1,src,.40)
 trim=shader(name+' pale horizontal rails',(.55,.48,.38) if name=='gold' else (.47,.55,.56),.6,.12,src)
 roof=shader(name+' observed pyramid surfaces',(.32,.25,.19) if name=='gold' else (.15,.27,.30),.55,.18,src)
 # Solid perimeter body with real visible horizontal banding; exact lower
 # window schedule and facade details are inferred, not measured.
 ring(st,P,-3.4,bodyY)
 for j,y in enumerate(np.arange(-.4,bodyY-1,3.6)):
  P1=C+(P-C)*1.003
  for i,a in enumerate(P1):
   b=P1[(i+1)%len(P1)];edge=b-a;N=max(2,int(np.linalg.norm(edge)/3.3))
   for k in range(N):
    u=a+edge*((k+.10)/N);v=a+edge*((k+.88)/N);wall(lit if (i*3+j*7+k*11)%13==0 else gl,u,v,y,min(y+2.45,bodyY))
  ring(trim,C+(P-C)*1.008,y-.27,y+.08)
 ring(trim,C+(P-C)*1.012,bodyY,roofY-.6)
 # Real roof base ring and apex; use layered stripes for the golden roof,
 # a distinctive triangular rib pattern for the green roof.
 for i,a in enumerate(Q):
  b=Q[(i+1)%4];poly(roof,[a,b,apex])
  if name=='gold':
   for t in np.linspace(.10,.88,7):
    a0=a+(apex-a)*t;b0=b+(apex-b)*t;a1=a+(apex-a)*(t+.023);b1=b+(apex-b)*(t+.023)
    # Offset millimeters outward to avoid z-fighting, relative to pyramid center.
    c=(a0+b0)/2;out=(c-apex);out[1]=0;out=out/max(np.linalg.norm(out),1e-6)*.09;poly(trim,[a0+out,b0+out,b1+out,a1+out])
  else:
   mid=(a+b)/2
   # Pale edge ribs on triangular crown are source-observed, widths inferred.
   c=(a+b)/2-apex;c[1]=0;c=c/max(np.linalg.norm(c),1e-6)*.08
   poly(trim,[a+c,a+(b-a)*.045+c,apex+c]);poly(trim,[b+c,b+(a-b)*.045+c,apex+c])
for k,v in V.items():
 me=bpy.data.meshes.new(k+' far-context mesh');me.from_pydata(v,[],F[k]);me.update();me.materials.append(bpy.data.materials[k]);o=bpy.data.objects.new(k+' far Puxi pyramid building',me);bpy.context.collection.objects.link(o);o.pass_index=6042;o['942 candidate']=True
print('942 physical far towers',sum(map(len,F.values())),flush=True)
