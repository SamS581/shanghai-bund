"""Physical Russo-Chinese Bank front reconstructed from measured five axes,
three native training views and 2012/2019 licensed references. Explicit
recessed windows, arched lower openings, columns and layered cornice.
All original geometry behind face retained; inferred decorative depth and
unobserved lower stone treated as PBR. Experimental, verify actual renders."""
import bpy,bmesh,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'russo-front-792';m=json.load(open(d/'window-axes-792-private.json'));b=json.load(open(d/'outline-794-private.json'))['fit'];t=json.load(open(d/'bake-795-private.json'));C=np.array(m['centerXZ']);ang=np.deg2rad(m['orientationEastDeg']);E=np.array([np.cos(ang),np.sin(ang)]);N=np.array([np.sin(ang),-np.cos(ang)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0));n0,n1=t['alongRangeM'];base=-3.4;Y=m['upperWindowCenterY'];axes=np.array(m['windowAxesAlongM']);top=b['corniceTop']['medianAlongHeightM'][1];corn=b['corniceBottom']['medianAlongHeightM'][1];frieze=b['friezeBottom']['medianAlongHeightM'][1]
def W(e,n,y):return tuple(cb+eb*e+nb*n+Vector((0,0,y)))
def sc(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate((a,b)):
  if isinstance(v,(int,float)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def mat(name,col,rough=.72,actual=False,night=.0):
 ma=bpy.data.materials.new('796 '+name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough
 geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);Z=sep.outputs['Z']
 if rough>.5:
  noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=45;noise.inputs['Detail'].default_value=3;l.new(geo.outputs['Position'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.13;bump.inputs['Distance'].default_value=.012;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
 q=n.new('ShaderNodeValue');q.name='796 inferred night';q['nightWeight']=night;q.outputs[0].default_value=0.;bs.inputs['Emission Color'].default_value=(.58,.31,.09,1) if rough>.5 else (.11,.08,.04,1);l.new(q.outputs[0],bs.inputs['Emission Strength'])
 if actual:
  sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb;dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=nb
  uv=n.new('ShaderNodeCombineXYZ');l.new(sc(n,l,'DIVIDE',sc(n,l,'SUBTRACT',dot.outputs['Value'],n0),n1-n0),uv.inputs[0]);v0,v1=t['heightRangeM'];l.new(sc(n,l,'DIVIDE',sc(n,l,'SUBTRACT',Z,v0),v1-v0),uv.inputs[1]);prior=bs.outputs[0]
  for mode,weight in [('day',.60),('dusk',.85),('night',.85)]:
   im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/f'{mode}-front-795-rgba.png'),check_existing=True);im.image.pack();im.extension='CLIP';l.new(uv.outputs[0],im.inputs[0]);q=n.new('ShaderNodeValue');q.name='796 observed '+mode;q['modeWeight']=weight;q.outputs[0].default_value=0.;em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(sc(n,l,'MULTIPLY',q.outputs[0],im.outputs['Alpha']),mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prior=mix.outputs[0]
  l.new(prior,out.inputs['Surface'])
 return ma
stone=mat('native front sandstone',(.37,.33,.28),actual=True,night=.34);trim=mat('physical carved trim',(.42,.37,.30),actual=True,night=.37);column=mat('carved stone columns',(.39,.34,.28),night=.45);glass=mat('inset dark multi pane glazing',(.025,.035,.038),.28,True,.02);frame=mat('window metal mullions',(.045,.038,.033),.38,False,.015);side=mat('mapped side sandstone',(.34,.29,.25),night=.18);roof=mat('roof coping',(.19,.17,.14),night=.10)
P={};F={}
def poly(k,ma,V):
 key=(k,ma.name);v=P.setdefault(key,[]);f=F.setdefault(key,[]);i=len(v);v.extend(V);f.append(tuple(range(i,i+len(V))))
def wall(k,ma,a,b,y0,y1,e=0):
 if b>a+.0001 and y1>y0+.0001:poly(k,ma,[W(e,a,y0),W(e,b,y0),W(e,b,y1),W(e,a,y1)])
def box(k,ma,e0,e1,a,b,y0,y1):
 if b<=a or y1<=y0:return
 v=[W(e,n,y) for y in (y0,y1) for e,n in ((e0,a),(e1,a),(e1,b),(e0,b))]
 for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:poly(k,ma,[v[j] for j in f])
def tube(k,ma,n,y0,y1,rad0,rad1,e=.18,sides=20):
 v=[W(e+r*math.cos(t),n+r*math.sin(t),y) for y,r in [(y0,rad0),(y1,rad1)] for t in np.linspace(0,2*np.pi,sides,endpoint=False)]
 for i in range(sides):poly(k,ma,[v[i],v[(i+1)%sides],v[sides+(i+1)%sides],v[sides+i]])
def wedge(k,ma,n,w,y0,y1,e0,e1):
 q=[(n-w/2,y0),(n+w/2,y0),(n,y1)]
 v=[W(e,a,b) for e in (e0,e1) for a,b in q]
 for f in [(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)]:poly(k,ma,[v[j] for j in f])
# Main upper window openings: two narrow outer, three broad inner.
upper=[];lower=[]
for i,x in enumerate(axes):
 outer=i in (0,4);w=1.85 if outer else 4.05;hi=b['upperWindowTopOuter' if outer else 'upperWindowTopInner']['medianAlongHeightM'][1];lo=b['upperWindowBottomOuter' if outer else 'upperWindowBottomInner']['medianAlongHeightM'][1];upper.append((x-w/2,x+w/2,lo,hi,False,3 if not outer else 2));w=1.95 if outer else 3.6;lower.append((x-w/2,x+w/2,-2.55,2.50 if outer else 3.15,not outer,3 if not outer else 2))
wins=upper+lower;ah=[n0,n1]+[u for a,b,lo,hi,arch,div in wins for u in (a,b)];yh=[base,frieze]+[y for a,b,lo,hi,arch,div in wins for y in (lo,hi)];ah=sorted(set(ah));yh=sorted(set(yh))
for a,b in zip(ah[:-1],ah[1:]):
 for lo,hi in zip(yh[:-1],yh[1:]):
  if any(w[0]<(a+b)/2<w[1] and w[2]<(lo+hi)/2<w[3] for w in wins):continue
  wall('solid native front masonry',stone,a,b,lo,hi)
# Recessed physical window reveals and arched fan geometry.
for a,b,lo,hi,arch,div in wins:
 e=-.38
 if not arch:
  wall('recessed glazing',glass,a,b,lo,hi,e)
  for xx in (a,b):poly('jamb return',stone,[W(0,xx,lo),W(0,xx,hi),W(e,xx,hi),W(e,xx,lo)])
  for yy in (lo,hi):poly('sill header reveal',stone,[W(0,a,yy),W(0,b,yy),W(e,b,yy),W(e,a,yy)])
 else:
  r=(b-a)/2;cy=hi-r;n=(a+b)/2;wall('lower recess glazing',glass,a,b,lo,cy,e)
  for xx in (a,b):poly('lower jamb',stone,[W(0,xx,lo),W(0,xx,cy),W(e,xx,cy),W(e,xx,lo)])
  th=np.linspace(0,np.pi,21);arc=np.stack((n-r*np.cos(th),cy+r*np.sin(th)),1)
  for (u,v),(u1,v1) in zip(arc[:-1],arc[1:]):
   poly('arched glazing',glass,[W(e,n,cy),W(e,u,v),W(e,u1,v1)]);poly('arched masonry infill',stone,[W(0,u,v),W(0,u1,v1),W(0,u1,hi),W(0,u,hi)]);poly('arch recess return',trim,[W(0,u,v),W(0,u1,v1),W(e,u1,v1),W(e,u,v)])
   # Solid raised architrave ring.
   U=np.array([u-n,v-cy]);V=np.array([u1-n,v1-cy]);U*=1+.18/r;V*=1+.18/r;poly('raised stone arch',column,[W(.14,u,v),W(.14,u1,v1),W(.14,n+V[0],cy+V[1]),W(.14,n+U[0],cy+U[1])])
 for n in np.linspace(a,b,div+1)[1:-1]:
  end=hi if not arch else hi-(b-a)*.20;wall('window mullions',frame,n-.025,n+.025,lo,end,e+.03)
 q=lo+(hi-lo)*.48;wall('horizontal glazing transom',frame,a,b,q-.035,q+.035,e+.03)
 box('projected stone sill',column,-.03,.20,a-.14,b+.14,lo-.15,lo)
# Actual facade broad columns between inner bays and outer raised pilasters.
for x in [(axes[1]+axes[2])/2,(axes[2]+axes[3])/2]:
 tube('physical round columns',column,x,3.20,frieze-.38,.39,.32,.18)
 for y,w,h in [(3.10,.60,.22),(3.34,.47,.18),(frieze-.64,.45,.24),(frieze-.39,.54,.22),(frieze-.19,.65,.19)]:
  box('column plinth and capital',column,-.07,.72,x-w/2,x+w/2,y,y+h)
 for i in range(4):tube('capital layered stone collars',column,x,frieze-.62+i*.10,frieze-.57+i*.10,.40+i*.025,.42+i*.025,.18)
for x in (n0+.52,(axes[0]+axes[1])/2,(axes[3]+axes[4])/2,n1-.52):
 box('outer pilaster shaft',column,-.05,.32,x-.32,x+.32,base,frieze-.45)
 box('pilaster capital',column,-.05,.48,x-.47,x+.47,frieze-.65,frieze-.14)
 for i in range(3):box('pilaster layered trim',column,-.05,.42+i*.05,x-.42-i*.06,x+.42+i*.06,frieze-.47+i*.13,frieze-.38+i*.13)
for x in (axes[0],axes[4]):
 wedge('outer lower triangular pediment',column,x,2.65,2.65,3.32,0,.35)
 box('outer upper flat header',column,0,.30,x-1.15,x+1.15,9.0,9.22)
 box('outer lower header',column,0,.30,x-1.27,x+1.27,2.48,2.68)
# Continuous upper frieze with sculpted trim and physical cornice dentils.
wall('photographic frieze face',trim,n0,n1,frieze,corn)
for y0,y1,e1 in [(corn, corn+.17,.35),(corn+.17,corn+.43,.48),(corn+.43,corn+.62,.63),(corn+.62,top-.14,.48),(top-.14,top,.67)]:
 box('deep stepped cornice',trim,-.12,e1,n0-.12,n1+.12,y0,y1)
for x in np.linspace(n0+.16,n1-.16,74):
 box('individual stone cornice dentils',column,.18,.42,x-.075,x+.075,corn+.05,corn+.31)
box('solid roof parapet',trim,-.42,.24,n0,n1,top,top+.48)
for x in (axes[0],axes[4]):
 box('roof block crown',column,-.40,.29,x-1.65,x+1.65,top+.48,top+.88);wedge('roof pediment crown',column,x,3.36,top+.88,top+1.35,-.40,.31)
for x in np.linspace(n0+.4,n1-.4,8):
 tube('roof finial silhouette analogue',column,x,top+.48,top+.78,.18,.09,.0,12)
# Solid sides/roof connect to actual existing mapped rear body.
back=-5.0
for x in (n0,n1):poly('solid side connection',side,[W(0,x,base),W(0,x,top),W(back,x,top),W(back,x,base)])
poly('roof connection',roof,[W(0,n0,top),W(back,n0,top),W(back,n1,top),W(0,n1,top)])
old=bpy.data.objects.get('solid building 178405875')
if old:
 bm=bmesh.new();bm.from_mesh(old.data);M=old.matrix_world.copy();I=M.inverted()
 for v in bm.verts:v.co=M@v.co
 res=bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=cb+eb*back,plane_no=eb,clear_outer=True,clear_inner=False)
 edges=[x for x in res['geom_cut'] if isinstance(x,bmesh.types.BMEdge) and x.is_boundary]
 if edges:
  try:bmesh.ops.holes_fill(bm,edges=edges,sides=0)
  except Exception:pass
 for v in bm.verts:v.co=I@v.co
 bm.to_mesh(old.data);bm.free();old.data.update()
for o in bpy.data.objects:
 if o.name.startswith('landmark 178405875 part ') and '796' not in o.name:o.hide_render=True;o.hide_viewport=True
for (name,mn),v in P.items():
 me=bpy.data.meshes.new('796 '+name);me.from_pydata(v,[],F[(name,mn)]);me.update();o=bpy.data.objects.new('landmark 178405875 part 796 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[mn]);o.pass_index=7961
rep={'buildingId':'178405875','widthM':float(n1-n0),'openingAxes':len(axes),'physicalUpperWindows':len(upper),'physicalLowerWindows':len(lower),'physicalArchedLowerWindows':sum(x[4] for x in lower),'faces':sum(map(len,F.values())),'corniceHeightWorldM':top,'limits':'Measured front window plane and outline, inferred recesses, profiles, lower arches and decorative relief from licensed visual references, no exact scan. Original mapped rear retained. Separate photographed appearances with physical fallback, no selection until actual tested.'};(d/'scene-796-public.json').write_text(json.dumps(rep,indent=2));print('796',rep,flush=True)
