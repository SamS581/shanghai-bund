"""Correct the oversized old Customs roof deck and reconstruct two measured
front pavilions. Explicitly remove obsolete lower roof strips and central
body block, preserve the measured upper tower/podium/flag and original
entrance. Rear pavilions approximate mirrored architecture, marked inferred."""
import bpy,bmesh,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'customs-front-661';s=p/'customs-side-672';m=json.load(open(d/'main-facade-663-report-private.json'));b=json.load(open(d/'main-body-corners-671-private.json'));r=json.load(open(d/'roof-pavilions-683-private.json'))['pavilions'];nr=json.load(open(s/'north-side-axes-673-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0));n0,n1=b['alongRangeM'];e0,e1=nr['rearEMedian'],b['cornerPlaneOffsetM'];deck=float(np.mean([v['lowerRimY'] for v in r.values()]));deck-=.12
# Replace the previously selected primary atlas by opening-aligned actual
# source colors. No source appearance changes in other modes.
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith(('679 ','landmark 679 ')):continue
 for q in ma.node_tree.nodes:
  if q.type!='TEX_IMAGE' or not q.image:continue
  fn=Path(bpy.path.abspath(q.image.filepath)).name
  repl={'main-facade-663-rgba.png':'east-aligned-dusk-684-rgba.png','north-facade-674-rgba.png':'north-aligned-dusk-684-rgba.png'}.get(fn)
  if repl:
   q.image=bpy.data.images.load(str(s/repl),check_existing=True)
   if not q.image.packed_file:q.image.pack()
report=[]
def clip_obj(o,cut):
 me=o.data;bm=bmesh.new();bm.from_mesh(me);M=o.matrix_world.copy();I=M.inverted()
 for v in bm.verts:v.co=M@v.co
 bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.00001,plane_co=(0,0,cut),plane_no=(0,0,1))
 rm=[f for f in bm.faces if f.calc_center_median().z>cut+.0001];bmesh.ops.delete(bm,geom=rm,context='FACES_ONLY')
 for v in bm.verts:v.co=I@v.co
 bm.to_mesh(me);bm.free();me.update();return len(rm)
for o in list(bpy.data.objects):
 if o.type!='MESH':continue
 if o.name in ['landmark 178407318 part 0','landmark 178407318 part 1'] or o.name.startswith('landmark 178407318 part 679 '):
  if 'roof closure' in o.name or 'upper roof rim' in o.name:
   o.hide_render=True;o.hide_viewport=True;report.append({'object':o.name,'hidden':True});continue
  vz=[float((o.matrix_world@v.co).z) for v in o.data.vertices]
  if vz and max(vz)>deck+.001:
   report.append({'object':o.name,'clippedFaces':clip_obj(o,deck)})
# Existing part3 broad roof cornices were tied to old 36.6m body. Part13's
# low box is likewise too wide/shifted. Remove only verified former bands.
for i in (3,13):
 o=bpy.data.objects[f'landmark 178407318 part {i}'];bm=bmesh.new();bm.from_mesh(o.data);rm=[]
 for f in bm.faces:
  z=[(o.matrix_world@v.co).z for v in f.verts];lo=min(z);hi=max(z)
  if (i==3 and 33.8<lo<37.2 and hi<37.2) or (i==13 and 26.5<lo<36.6 and hi<=36.6):rm.append(f)
 bmesh.ops.delete(bm,geom=rm,context='FACES_ONLY');bm.to_mesh(o.data);bm.free();o.data.update();report.append({'object':o.name,'removedFormerRoofFaces':len(rm)})
def W(e,n,y):return tuple(cb+eb*float(e)+nb*float(n)+Vector((0,0,float(y))))
def make_mat(name,col,rough=.74):
 ma=bpy.data.materials.new('687 '+name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;tex=n.new('ShaderNodeTexCoord');q=n.new('ShaderNodeTexNoise');q.inputs['Scale'].default_value=45;q.inputs['Detail'].default_value=3;l.new(tex.outputs['Object'],q.inputs['Vector']);bb=n.new('ShaderNodeBump');bb.inputs['Strength'].default_value=.13;bb.inputs['Distance'].default_value=.016;l.new(q.outputs['Fac'],bb.inputs['Height']);l.new(bb.outputs['Normal'],bs.inputs['Normal']);sw=n.new('ShaderNodeValue');sw.name='687 inferred night wash';sw.outputs[0].default_value=0;sw['nightWeight']=.52;l.new(sw.outputs[0],bs.inputs['Emission Strength']);bs.inputs['Emission Color'].default_value=(.52,.19,.026,1);return ma
stone=make_mat('pavilion stone',(.28,.24,.21));mold=make_mat('cornice limestone',(.30,.25,.21));dark=make_mat('pavilion arch recess',(.032,.028,.024));roof=make_mat('flat roof',(.16,.135,.12));cap=make_mat('cap dark roof',(.095,.08,.073))
def mesh(name,V,F,ma,uv=False):
 me=bpy.data.meshes.new('687 '+name);me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('landmark 178407318 part 687 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(ma);o.pass_index=6001
 if uv:
  layer=me.uv_layers.new(name='pavilion face UV')
  for poly in me.polygons:
   for j,i in enumerate(poly.loop_indices):layer.data[i].uv=[(0,0),(1,0),(1,1),(0,1)][j]
 return o
def box(name,eL,eR,nL,nR,yL,yR,ma):
 V=[W(e,n,y) for y in [yL,yR] for e,n in [(eL,nL),(eR,nL),(eR,nR),(eL,nR)]];F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];return mesh(name,V,F,ma)
# True roof deck under pavilions and new central raised plinth. Central
# pedestal extent is inferred from measured tower geometry, not treated as scan.
box('measured roof deck',e0,e1,n0,n1,deck-.15,deck,roof)
box('physical continuous upper parapet east',e1-.35,e1+.25,n0,n1,deck-.10,deck+.48,mold)
box('physical continuous upper parapet north',e0,e1,n1-.30,n1+.20,deck-.10,deck+.48,mold)
box('physical continuous upper parapet south',e0,e1,n0-.20,n0+.30,deck-.10,deck+.48,mold)
box('physical continuous upper parapet west',e0-.20,e0+.25,n0,n1,deck-.10,deck+.48,mold)
box('inferred central base below measured podium',-19.2,-3.1,-9.8,9.8,deck,36.6,stone)
# Low stone balustrade on roof's visible intermediate parapet, explicitly
# inferred profiles following actual roof photographs.
for n in np.linspace(-11.8,11.8,25):
 box('roof parapet ornamental block',e1-.28,e1+.02,n-.12,n+.12,deck+.04,deck+.38,mold)
poly=np.array([[-1,-.7],[-.7,-1],[.7,-1],[1,-.7],[1,.7],[.7,1],[-.7,1],[-1,.7]])
def P(v,level,scale):
 e,n,re,rn,yt,yb=v;return [W(e+q[0]*re*scale,n+q[1]*rn*scale,level) for q in poly]
def ring(name,v,y0,y1,f0,f1,ma):
 A=P(v,y0,f0);B=P(v,y1,f1);F=[(i,(i+1)%8,8+(i+1)%8,i+8) for i in range(8)];F.extend([tuple(range(7,-1,-1)),tuple(range(8,16))]);return mesh(name,A+B,F,ma)
def actual_face_ma(k,i,src):
 ma=stone.copy();ma.name=f'687 {k} wall face {i}';n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(x for x in n if x.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket;uv=n.new('ShaderNodeTexCoord');t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(src),check_existing=True);t.image.pack();t.extension='CLIP';l.new(uv.outputs['UV'],t.inputs[0]);em=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],em.inputs[0]);sw=n.new('ShaderNodeValue');sw.name='687 observed dusk';sw.outputs[0].default_value=0;sw['targetDuskWeight']=.83;x=n.new('ShaderNodeMath');x.operation='MULTIPLY';l.new(sw.outputs[0],x.inputs[0]);l.new(t.outputs['Alpha'],x.inputs[1]);mix=n.new('ShaderNodeMixShader');l.new(x.outputs[0],mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);return ma
pv=[]
for kind,row in r.items():pv.append((kind,row['parameters'],True))
# Rear cap placement is a bounded architectural assumption based on the
# measured plan and visible source silhouette, not measured rear geometry.
for kind,row in r.items():
 v=list(row['parameters']);v[0]=e0+3.9;pv.append(('rear inferred '+kind,v,False))
for k,v,observed in pv:
 e,n,re,rn,yt,yb=v;yb=max(deck,yb);v=list(v);v[5]=yb
 ring(k+' lower stone plinth',v,yb-.05,yb+.22,.87,.87,mold);A=P(v,yb+.22,.80);B=P(v,yt-.95,.80)
 for i in range(8):
  j=(i+1)%8;f=d/f'{k}-pavilion-face-{i}-686-rgba.png';ma=actual_face_ma(k,i,f) if observed and f.exists() else stone
  mesh(k+f' physical wall face {i}',[A[i],A[j],B[j],B[i]],[(0,1,2,3)],ma,True)
 # Layered cap matching actual silhouette, fully solid roof not a flat card.
 ring(k+' cap neck',v,yt-.95,yt-.70,.81,.91,mold)
 ring(k+' cap fascia',v,yt-.70,yt-.37,.96,1.0,mold)
 ring(k+' cap top',v,yt-.37,yt,1.0,.89,cap)
 # Actual façade panels have arched decorative opening on broad outward
 # sides. Model stone framing relief on actual walls, no extra fake roof.
 # A slim layered frame around actual panel; dark glazed surface is inferred.
 for i in [1,3,5]:
  j=(i+1)%8;A0=np.array(A[i]);A1=np.array(A[j]);B0=np.array(B[i]);B1=np.array(B[j]);cen=(A0+A1+B0+B1)/4;axis=A1-A0;axis/=np.linalg.norm(axis);wd=np.linalg.norm(A1-A0);h=yt-.95-(yb+.22);nvec=np.cross(axis,np.array([0,0,1.]));mid=np.array(W(e,n,0));nvec*=np.sign(np.dot(nvec,cen-mid));normal=.055*nvec
  # Window jambs small dimensional stone surfaces, not replacing photo art.
  for off in [-.19,.19]:
   u0=cen+axis*wd*off+normal;lo=u0.copy();lo[2]=yb+.76;hi=u0.copy();hi[2]=yt-1.8;P0=lo-axis*.055;P1=lo+axis*.055;P2=hi+axis*.055;P3=hi-axis*.055;mesh(k+f' panel edge {i} {off}',[P0,P1,P2,P3],[(0,1,2,3)],mold)
rep={'roofDeckHeightM':deck,'previousDeckHeightM':36.6,'frontPavilionsMeasured':2,'rearPavilionsInferred':2,'removedOrClippedParts':report,'limits':'Fit based on actual native training silhouette measurements; lower deck inferred from their base rims. Rear pavilions and trim are modeled. Existing independently measured tower/podium and entrance preserved. Needs actual independent and walking-height mode comparison.'};(d/'roof-687-scene-report-public.json').write_text(json.dumps(rep,indent=2));print('687',rep,flush=True)
if '--save687' in __import__('sys').argv:bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-687-customs-roof-body-candidate.blend'))
