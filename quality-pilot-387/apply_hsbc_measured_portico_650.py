"""Replace confirmed incorrect procedural portico column components with
four actual measured upright column axes, true approximate diameter and
physically modeled flutes, capitals and plinths. Keep surrounding masonry.
No new camera-facing photo layers; actual independent tests required."""
import bpy,bmesh,numpy as np,math,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-front-646';r=json.load(open(d/'portico-fit-647-private.json'));size=json.load(open(d/'column-radius-fit-648-private.json'));C=np.array(r['centerXZ']);ang=math.radians(r['eastNormalAngleDeg']);E=np.array([math.cos(ang),math.sin(ang)]);N=np.array([math.sin(ang),-math.cos(ang)]);lo=r['shaftBottomY'];hi=r['shaftTopY'];rad=size['commonRadiusM'];sp=r['equalColumnSpacingM']
# Actual dark/shaded stone colors sampled from measured training shaft
# interiors, not a matched holdout. Avoid neighboring dark window bays.
median=np.array(json.load(open(d/'portico-stone-calibration-650-private.json'))['trainingStoneSRGBMedian'])
def linear(v):return float(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)
def B(v):return (float(v[0]),float(-v[2]),float(v[1]))
def mat(name,col,dusk):
 m=bpy.data.materials.new('650 '+name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');out=n.get('Material Output');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=.76;b.inputs['Specular IOR Level'].default_value=.18
 t=n.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=60;t.inputs['Detail'].default_value=3.;uv=n.new('ShaderNodeTexCoord');l.new(uv.outputs['Object'],t.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.12;bump.inputs['Distance'].default_value=.014;l.new(t.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],b.inputs['Normal'])
 v=n.new('ShaderNodeValue');v.name='650 column dusk observed tone';v.outputs[0].default_value=0.;em=n.new('ShaderNodeEmission');em.inputs[0].default_value=(*[linear(q) for q in dusk],1);mix=n.new('ShaderNodeMixShader');l.new(v.outputs[0],mix.inputs[0]);l.new(b.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);night=n.new('ShaderNodeValue');night.name='650 column night stone wash';night.outputs[0].default_value=0.;l.new(night.outputs[0],b.inputs['Emission Strength']);b.inputs['Emission Color'].default_value=(.23,.15,.075,1);return m
stone=mat('actual portico limestone',(.27,.235,.195),median);trim=mat('molded limestone trim',(.22,.19,.15),median*.94)
# Inspect existing part3 connected components in exact geometry. Detect old
# tall cylindrical shaft components around the erroneous 3.26m spaced row.
o=bpy.data.objects['landmark 178407325 part 3'];M=o.matrix_world.copy();bm=bmesh.new();bm.from_mesh(o.data);bm.verts.ensure_lookup_table();comp=[];seen=set()
for v in bm.verts:
 if v in seen:continue
 stack=[v];seen.add(v);G=[]
 while stack:
  q=stack.pop();G.append(q)
  for e in q.link_edges:
   w=e.other_vert(q)
   if w not in seen:seen.add(w);stack.append(w)
 V=np.array([M@v.co for v in G]);XZ=V[:,[0,1]].copy();XZ[:,1]*=-1;ee=(XZ-C)@E;nn=(XZ-C)@N;z=V[:,2];comp.append((G,np.array([ee.mean(),nn.mean()]),[ee.min(),ee.max(),nn.min(),nn.max(),z.min(),z.max()]))
centers=[]
for G,c,b in comp:
 e0,e1,n0,n1,z0,z1=b
 if z1-z0>9 and e1-e0<3.8 and n1-n0<3.8 and .2< c[0]<4 and -22<c[1]<10 and 3.5<z0<6.0 and 17<z1<20:centers.append(c)
assert 4<=len(centers)<=12,('unexpected old shaft count',len(centers))
remove=[];n0=min(x[1] for x in centers);n1=max(x[1] for x in centers);mid=(n0+n1)/2
for G,c,b in comp:
 e0,e1,nn0,nn1,z0,z1=b
 # Old column shafts, separate caps/bases and adjacent narrow decorations.
 if any(np.linalg.norm(c-q)<1.48 for q in centers) and e1-e0<2.9 and nn1-nn0<2.9 and z0>=4.45 and z1<=19.18:remove.extend(G)
 # Old narrow portico entablature only, not continuous wide building cornice.
 elif 17<nn1-nn0<25 and abs(c[1]-mid)<1.4 and e1-e0<3.5 and .2<c[0]<4 and z0>=18.20 and z1<19.25:remove.extend(G)
bmesh.ops.delete(bm,geom=remove,context='VERTS');bm.to_mesh(o.data);bm.free();o.data.update()
def mesh(name,V,F,ma,smooth=False):
 me=bpy.data.meshes.new(name);me.from_pydata([B(x) for x in V],[],F);me.update();o=bpy.data.objects.new('landmark 178407325 part 650 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(ma);o.pass_index=6002
 for f in me.polygons:f.use_smooth=smooth
 return o
def lathe(name,xz,profile,ma,K=96,flutes=False,smooth=True):
 V=[];F=[]
 for y,rr in profile:
  for i in range(K):
   a=2*math.pi*i/K;r0=rr-(.033*(.5+.5*math.cos(24*a)) if flutes else 0);V.append((xz[0]+r0*math.cos(a),y,xz[1]+r0*math.sin(a)))
 for j in range(len(profile)-1):
  for i in range(K):
   k=(i+1)%K;F.append((j*K+i,(j+1)*K+i,(j+1)*K+k,j*K+k))
 return mesh(name,V,F,ma,smooth)
def box(name,center,xwidth,nwidth,y0,y1,ma):
 V=[]
 for y in [y0,y1]:
  for e,n in [(1,1),(1,-1),(-1,-1),(-1,1)]:
   X=np.array(center)+E*xwidth*.5*e+N*nwidth*.5*n;V.append((X[0],y,X[1]))
 F=[(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0),(7,6,5,4),(0,1,2,3)];o=mesh(name,V,F,ma);bv=o.modifiers.new('Stone eased corners','BEVEL');bv.width=.045;bv.segments=2;return o
for i,xy in enumerate(r['columnTopWorldM']):
 xz=np.array([xy[0],xy[2]]);box(f'column square plinth {i}',xz,2.45,2.45,lo-.31,lo+.11,trim)
 lathe(f'column molded base {i}',xz,[(lo+.08,rad*1.18),(lo+.19,rad*1.21),(lo+.31,rad*1.15),(lo+.43,rad)],trim)
 profile=[(float(y),rad*(1-.10*t)) for t,y in zip(np.linspace(0,1,22),np.linspace(lo+.40,hi-.30,22))]
 lathe(f'actual measured 24-flute shaft {i}',xz,profile,stone,144,True)
 lathe(f'capital neck and modeled Corinthian profile {i}',xz,[(hi-.35,rad*.90),(hi-.16,rad*.91),(hi,rad*1.11),(hi+.28,rad*1.19),(hi+.46,rad*1.14)],trim,96)
 box(f'capital square abacus {i}',xz,2.40,2.40,hi+.44,hi+.67,trim)
# Broad aligned entablature, following measured full portico span.
box('actual centered portico lower architrave',C,2.10,3*sp+2.70,hi+.65,hi+1.12,stone)
box('actual centered portico upper trim',C,2.34,3*sp+2.94,hi+1.12,hi+1.36,trim)
# Existing old front is two continuous photo planes, e around +0.5m
# in the new measured column coordinates. They would hide the actual
# shafts. Cut ONLY the measured portico rectangle, preserve rest and UVs.
opening=[];hw=sp*1.5+1.32;zlo=lo-.30;zhi=hi+.67
Cbl=Vector((float(C[0]),float(-C[1]),0));Nbl=Vector((float(N[0]),float(-N[1]),0))
for part in [0,1]:
 obj=bpy.data.objects.get(f'landmark 178407325 part {part}')
 if not obj:continue
 M=obj.matrix_world.copy();inv=M.inverted();bm=bmesh.new();bm.from_mesh(obj.data)
 for vv in bm.verts:vv.co=M@vv.co
 for pt,norm in [(Cbl+Nbl*(-hw),Nbl),(Cbl+Nbl*hw,Nbl),((0,0,zlo),(0,0,1)),((0,0,zhi),(0,0,1))]:
  bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=pt,plane_no=norm)
 bad=[]
 for f in bm.faces:
  c=f.calc_center_median();nn=(np.array([c.x,-c.y])-C)@N
  if -hw+.001<nn<hw-.001 and zlo+.001<c.z<zhi-.001:bad.append(f)
 bmesh.ops.delete(bm,geom=bad,context='FACES')
 for vv in bm.verts:vv.co=inv@vv.co
 bm.to_mesh(obj.data);bm.free();obj.data.update();opening.append({'part':part,'removedPorticoFaces':len(bad)})
# Recess depth was not measured yet, so explicitly modeled 2.4m. Actual
# photographs show three shaded bays behind the four shafts. Back wall and
# simple frame geometry follow source appearance, not fabricated texture.
back=mat('modeled recessed portico masonry',(.115,.093,.075),median*.63)
glass=mat('modeled dark historic glazing',(.030,.032,.032),median*.22)
frame=mat('modeled recessed window frame',(.12,.105,.085),median*.52)
bc=C-E*2.4;box('modeled recessed back wall',bc,.30,2*hw,zlo,zhi,back)
for sign in [-1,1]:
 cc=C+N*sign*(hw-.12)-E*.94
 box('portico side masonry return '+str(sign),cc,2.90,.34,zlo,zhi,back)
for k in range(3):
 n=(k-1)*sp;cc=bc+N*n+E*.18
 for j,(y0,y1) in enumerate([(lo+1.1,lo+4.7),(lo+5.35,lo+8.35),(lo+9.0,hi-.65)]):
  box(f'bay {k} glazing {j}',cc,.045,2.10,y0,y1,glass)
  for u in [-1.03,0,1.03]:
   box(f'bay {k} vertical frame {j} {u}',cc+N*u+E*.045,.08,.10,y0,y1,frame)
  for y in [y0,(y0+y1)*.5,y1]:
   box(f'bay {k} horizontal frame {j} {y}',cc+E*.045,.08,2.2,y-.06,y+.06,frame)
rep={'opening':opening,'backWallDepthEstimateM':2.4,'oldColumnsDetected':len(centers),'oldComponentCentersEN':np.array(centers).tolist(),'oldVerticesRemoved':len(remove),'newColumns':4,'actualCenterXZ':r['centerXZ'],'actualColumnSpacingM':sp,'actualShaftHeightM':hi-lo,'actualDiameterM':2*rad,'trainingStoneSRGBMedian':median.tolist(),'limits':'Measured columns, approximate actual-profile base/capital/24-flute relief and entablature; genuine observed training stone color. Back wall and wider facade not reconstructed. Actual independent render required.'};(d/'scene-report-650-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-650-hsbc-measured-portico-candidate.blend'))
