"""Add the source-measured south wall of HSBC as coherent relief geometry.
The rear remains a mapped mass; unobserved windows and wall return inferred.
Dusk native atlas is restricted to corroborated fixed metric pixels."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'hsbc-south-flank-903';r=json.load(open(d/'atlas-905-public.json'))
C=np.array(r['centerXZ']);N=np.array(r['normalXZ']);T=np.array(r['alongAxisXZ']);O=Vector((C[0],-C[1],0));n=Vector((N[0],-N[1],0));t=Vector((T[0],-T[1],0));lo,hi=r['alongRangeM'];bottom,top=r['heightRangeM'];walltop=25.48
image=bpy.data.images.load(str(d/'dusk-side-905-rgba.png'),check_existing=True)
def pos(e,u,y):return tuple(O+n*float(e)+t*float(u)+Vector((0,0,float(y))))
def material(name,col,rough,photo=True):
 ma=bpy.data.materials.new('906 '+name);ma.use_nodes=True;nt=ma.node_tree;nodes=nt.nodes;links=nt.links;bs=nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough
 if not photo:return ma
 geo=nodes.new('ShaderNodeNewGeometry')
 def math(op,a,b):
  q=nodes.new('ShaderNodeMath');q.operation=op
  for i,v in enumerate((a,b)):
   if isinstance(v,(int,float)):q.inputs[i].default_value=v
   else:links.new(v,q.inputs[i])
  return q.outputs[0]
 def dot(a,b):
  q=nodes.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';links.new(a,q.inputs[0]);q.inputs[1].default_value=b;return q.outputs['Value']
 q=nodes.new('ShaderNodeVectorMath');q.operation='SUBTRACT';links.new(geo.outputs['Position'],q.inputs[0]);q.inputs[1].default_value=O
 a=dot(q.outputs[0],t);xyz=nodes.new('ShaderNodeSeparateXYZ');links.new(geo.outputs['Position'],xyz.inputs[0]);uv=nodes.new('ShaderNodeCombineXYZ');links.new(math('DIVIDE',math('SUBTRACT',a,lo),hi-lo),uv.inputs[0]);links.new(math('DIVIDE',math('SUBTRACT',xyz.outputs['Z'],bottom),top-bottom),uv.inputs[1])
 tx=nodes.new('ShaderNodeTexImage');tx.image=image;tx.extension='CLIP';links.new(uv.outputs[0],tx.inputs[0])
 gate=math('GREATER_THAN',dot(geo.outputs['True Normal'],n),.65);mode=nodes.new('ShaderNodeValue');mode.name='906 native dusk side';mode.outputs[0].default_value=0
 w=math('MULTIPLY',math('MULTIPLY',tx.outputs['Alpha'],gate),mode.outputs[0]);em=nodes.new('ShaderNodeEmission');links.new(tx.outputs['Color'],em.inputs[0]);mix=nodes.new('ShaderNodeMixShader');links.new(w,mix.inputs[0]);links.new(bs.outputs[0],mix.inputs[1]);links.new(em.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],nodes.get('Material Output').inputs['Surface']);return ma
stone=material('stone',(.48,.43,.37),.74);trim=material('limestone trim',(.52,.47,.40),.73);gl=material('dark bronze glass',(.038,.046,.043),.29);mull=material('mullions',(.07,.058,.044),.47,False);roof=material('coping and backing',(.29,.26,.22),.8,False)
V={};F={}
def mesh(ma,pts):
 key=ma.name;v=V.setdefault(key,[]);f=F.setdefault(key,[]);k=len(v);v.extend(pts);f.append(tuple(range(k,k+len(pts))))
def face(ma,e,a,b,y0,y1):
 # t points east, n south. In Blender XY, t cross up points +south.
 mesh(ma,[pos(e,a,y0),pos(e,b,y0),pos(e,b,y1),pos(e,a,y1)])
def box(ma,e0,e1,a,b,y0,y1):
 vs=[pos(e,q,y) for y in (y0,y1) for e,q in [(e0,a),(e1,a),(e1,b),(e0,b)]]
 # closed then recalc normals.
 for ids in ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):mesh(ma,[vs[i] for i in ids])
# Rectified actual south-window centers. Rear end visually occluded;
# regular continuation of approximate spacing is explicitly inferred.
axes=[-29.4,-24.2,-19.45,-14.5,-10.55,-6.15,-1.90,3.35,9.0]
rows=[(5.0,8.35,1.40),(9.95,13.45,1.40),(15.10,18.1,1.37),(21.25,24.10,1.50)]
wins=[(a-w/2,a+w/2,y0,y1) for a in axes for y0,y1,w in rows if a-w/2>lo and a+w/2<hi]
u=sorted(set([lo,hi]+[v for q in wins for v in q[:2]]));ys=sorted(set([bottom,walltop]+[v for q in wins for v in q[2:]]))
for a,b in zip(u[:-1],u[1:]):
 for y0,y1 in zip(ys[:-1],ys[1:]):
  if any(q[0]<(a+b)/2<q[1] and q[2]<(y0+y1)/2<q[3] for q in wins):continue
  face(stone,.04,a,b,y0,y1)
for a,b,y0,y1 in wins:
 face(gl,-.22,a,b,y0,y1)
 for aa in [a,b]:mesh(trim,[pos(.04,aa,y0),pos(.04,aa,y1),pos(-.22,aa,y1),pos(-.22,aa,y0)])
 for yy in [y0,y1]:mesh(trim,[pos(.04,a,yy),pos(.04,b,yy),pos(-.22,b,yy),pos(-.22,a,yy)])
 box(trim,-.03,.14,a-.12,b+.12,y0-.16,y0);box(trim,-.03,.15,a-.13,b+.13,y1,y1+.15)
 for x in [a+.07,(a+b)/2,b-.07]:face(mull,-.20,x-.018,x+.018,y0,y1)
 for f in [.50,.82]:face(mull,-.195,a,b,y0+(y1-y0)*f-.025,y0+(y1-y0)*f+.025)
for y0,y1,z in [(3.8,4.12,.20),(4.12,4.35,.29),(19.0,19.22,.22),(19.22,19.55,.42),(19.55,19.88,.29),(24.79,25.05,.32),(25.05,25.48,.45)]:
 box(trim,-.15,z,lo,hi,y0,y1)
for a in [lo+.3,-16.7,hi-.43]:
 box(trim,-.06,.15,a-.32,a+.32,bottom,19.04)
 for y in np.linspace(bottom+.28,18.7,30):box(trim,.15,.18,a-.34,a+.34,y-.028,y+.028)
# Solid returns into existing 840 shell, not a detached photograph.
for a in [lo,hi]:
 mesh(stone,[pos(.04,a,bottom),pos(-1.75,a,bottom),pos(-1.75,a,walltop),pos(.04,a,walltop)])
box(roof,-1.85,.04,lo,hi,25.22,25.48)
for ma in V:
 me=bpy.data.meshes.new(ma+' side geometry');me.from_pydata(V[ma],[],F[ma]);me.materials.append(bpy.data.materials[ma]);me.update()
 ob=bpy.data.objects.new(ma+' HSBC south flank',me);bpy.context.collection.objects.link(ob);ob.pass_index=6002
 # correct main face normal if needed (south gate). Main face winding
 # uses eastward tangent then up, outward south in Blender local axes.
 ob['906 candidate']=True
rep={'measuredPlane':r['centerXZ'],'frontCornerXZ':r['frontCornerXZ'],'lengthM':hi-lo,'physicalWindowRecesses':len(wins),'meshFaces':sum(map(len,F.values())),'observedCoverage':r['corroboratedCoverage'],'limits':'Observed south plane and upper opening locations; exact relief, lower/rear surfaces and appearance other than dusk inferred. Existing entire front retained, candidate must be validated in novel views.'};(d/'scene-906-public.json').write_text(json.dumps(rep,indent=2));print('906',rep,flush=True)
