"""Reconstruct the Art Deco Trade Union building as a coherent stepped
physical front: measured facade width, six measured main window axes, real
side-pier/crown positions, existing mapped rear footprint. Separate licensed
day/night and near-normal actual dusk radiance. No whole-photo holdout read."""
import bpy,bmesh,json,numpy as np,math
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'trade-union-front-689'
r=json.load(open(d/'window-axes-690-private.json'));m=json.load(open(d/'front-clean-696-private.json'));o0=json.load(open(d/'outline-693-private.json'));crown=json.load(open(d/'crown-691-private.json'))['features'];dn=json.load(open(d/'day-night-699-private.json'))
C=np.array(m['centerXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0))
n0,n1=o0['alongRangeM'];base=-3.4;shoulder=float(np.mean(o0['roofShoulderHeightsM']))
def loc(key):
 X=np.array(crown[key]['worldM']);return float((X[[0,2]]-C)@E),float((X[[0,2]]-C)@N),float(X[1])
tipE,tipN,tipY=loc('centralStoneTip');flagE,flagN,flagY=loc('flagPoleTop');lE,lN,lY=loc('leftPierTop');rE,rN,rY=loc('rightPierTop')
def W(e,n,y):return tuple(cb+eb*float(e)+nb*float(n)+Vector((0,0,float(y))))
def scalar(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate((a,b)):
  if isinstance(v,(int,float)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def make_mat(name,col,rough=.72,atlas=False,glass=False):
 ma=bpy.data.materials.new('700 '+name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Specular IOR Level'].default_value=.32
 geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);Z=sep.outputs['Z']
 if not glass:
  tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=50;tex.inputs['Detail'].default_value=3;l.new(geo.outputs['Position'],tex.inputs['Vector']);b=n.new('ShaderNodeBump');l.new(tex.outputs['Fac'],b.inputs['Height']);b.inputs['Strength'].default_value=.13;b.inputs['Distance'].default_value=.012;l.new(b.outputs[0],bs.inputs['Normal'])
 sw=n.new('ShaderNodeValue');sw.name='700 inferred night wash';sw['nightWeight']=.016 if glass else .12;sw.outputs[0].default_value=0.;bs.inputs['Emission Color'].default_value=(.42,.20,.060,1) if not glass else (.12,.12,.11,1);l.new(sw.outputs[0],bs.inputs['Emission Strength'])
 if atlas:
  sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb;dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=nb;N0=dot.outputs['Value'];prev=bs.outputs[0]
  def tex(file,ar,hr):
   u=scalar(n,l,'DIVIDE',scalar(n,l,'SUBTRACT',N0,ar[0]),ar[1]-ar[0]);v=scalar(n,l,'DIVIDE',scalar(n,l,'SUBTRACT',Z,hr[0]),hr[1]-hr[0]);uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs[0]);l.new(v,uv.inputs[1]);im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(file),check_existing=True);im.image.pack();im.extension='CLIP';im.interpolation='Linear';l.new(uv.outputs[0],im.inputs[0]);return im
  day=tex(d/'day-front-699-rgba.png',dn['day']['alongRangeM'],dn['day']['heightRangeM'])
  # Physical color fallback for dusk under absent actual observation. Derive
  # source albedo cautiously; visible day/native look is a separate layer.
  tint=n.new('ShaderNodeMixRGB');l.new(day.outputs['Alpha'],tint.inputs[0]);tint.inputs[1].default_value=(*col,1);l.new(day.outputs['Color'],tint.inputs[2]);l.new(tint.outputs[0],bs.inputs['Base Color'])
  for mode,im,weight in [('day',day,.85),('dusk',tex(d/'front-clean-696-rgba.png',m['alongRangeM'],m['heightRangeM']),.92),('night',tex(d/'night-front-699-rgba.png',dn['night']['alongRangeM'],dn['night']['heightRangeM']),.88)]:
   v=n.new('ShaderNodeValue');v.name='700 observed '+mode;v['modeWeight']=weight;v.outputs[0].default_value=0.;alpha=im.outputs['Alpha']
   if mode=='dusk':
    # Actual dusk lower mask still contains branches. Keep photo fidelity in
    # clear upper facade; use sharp day albedo physically shaded below.
    t=scalar(n,l,'DIVIDE',scalar(n,l,'SUBTRACT',Z,7.8),2.4);t=scalar(n,l,'MINIMUM',1.,scalar(n,l,'MAXIMUM',0.,t));alpha=scalar(n,l,'MULTIPLY',alpha,t)
   em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);q=n.new('ShaderNodeMixShader');l.new(scalar(n,l,'MULTIPLY',v.outputs[0],alpha),q.inputs[0]);l.new(prev,q.inputs[1]);l.new(em.outputs[0],q.inputs[2]);prev=q.outputs[0]
  l.new(prev,out.inputs['Surface'])
 return ma
stone=make_mat('actual front stone',(.29,.23,.16),atlas=True);glass=make_mat('actual front glazing',(.032,.035,.038),.28,True,True);trim=make_mat('physical trim actual front',(.31,.25,.17),atlas=True);side=make_mat('inferred side masonry',(.28,.23,.17));roof=make_mat('inferred roof',(.15,.14,.12));black=make_mat('actual entrance polished stone',(.025,.025,.026),.35,True);metal=make_mat('dark window mullion',(.035,.037,.04),.25,False,True);gold=make_mat('flagpole and bronze entrance ornament',(.26,.16,.025),.36)
# Keep mapped rear footprint; cut only old front volume so the new body does
# not collide with the old wall. Restore mode setup cannot reveal old facade.
old=bpy.data.objects['solid building 178405872'];bm=bmesh.new();bm.from_mesh(old.data);M=old.matrix_world.copy();I=M.inverted()
for v in bm.verts:v.co=M@v.co
cut=-10.;res=bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=cb+eb*cut,plane_no=eb,clear_outer=True,clear_inner=False)
edges=[x for x in res['geom_cut'] if isinstance(x,bmesh.types.BMEdge) and x.is_boundary]
if edges:
 try:bmesh.ops.holes_fill(bm,edges=edges,sides=0)
 except Exception:pass
for v in bm.verts:v.co=I@v.co
bm.to_mesh(old.data);bm.free();old.data.update()
oldFacades=[]
for o in bpy.data.objects:
 if o.name.startswith('landmark 178405872 part ') and '700' not in o.name:
  oldFacades.append(o.name);o.hide_render=True;o.hide_viewport=True
V={};F={}
def poly(name,ma,P):
 k=(name,ma.name);v=V.setdefault(k,[]);f=F.setdefault(k,[]);i=len(v);v.extend([tuple(q) for q in P]);f.append(tuple(range(i,i+len(P))))
def box(name,ma,e0,e1,a,b,y0,y1):
 P=[W(e,n,y) for y in [y0,y1] for e,n in [(e0,a),(e1,a),(e1,b),(e0,b)]]
 for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:poly(name,ma,[P[j] for j in f])
def wall(name,ma,a,b,lo,hi,e):
 if b-a>1e-5 and hi-lo>1e-5:poly(name,ma,[W(e,a,lo),W(e,b,lo),W(e,b,hi),W(e,a,hi)])
def recess(name,ma,a,b,lo,hi,front,depth=.42,div=3):
 back=front-depth;wall(name+' actual rear inset',ma,a,b,lo,hi,back)
 for x in [a,b]:poly(name+' masonry return',stone,[W(front,x,lo),W(front,x,hi),W(back,x,hi),W(back,x,lo)])
 for y in [lo,hi]:poly(name+' head sill',stone,[W(front,a,y),W(front,b,y),W(back,b,y),W(back,a,y)])
 for n in np.linspace(a,b,div+1)[1:-1]:wall(name+' mullions',metal,n-.032,n+.032,lo,hi,back+.05)
 if div>1:wall(name+' transom',metal,a,b,hi-(hi-lo)*.26-.032,hi-(hi-lo)*.26+.032,back+.05)
# Fitted main axes and near-frontal training-photo estimate of side-pier
# openings. Widths and lower rows follow actual rectified daylight reference.
axes=[-5.27]+list(r['windowAxesAlongM'])+[15.09];wins=[]
for i,x in enumerate(axes):
 for j in range(4):
  y=r['upperWindowCenterY']-j*r['levelSpacingM'];w=.83 if i in (0,7) else 1.52
  wins.append((x-w/2,x+w/2,y-.89,y+.89,glass,2 if i in (0,7) else 3))
 # Ground-floor actual windows from daylight reference; center is entry.
 if i not in (3,4):
  w=.84 if i in (0,7) else 1.47;wins.append((x-w/2,x+w/2,-1.62,1.12,glass,2 if i in (0,7) else 3))
# Central crown pair of long narrow openings, aligned to upper face source.
for x in [3.63,6.24]:
 for y in [24.25,21.4]:wins.append((x-.27,x+.27,y-.91,y+.91,glass,1))
# Actual stone-framed dark entrance; front width and doorway depth modeled.
door=(1.15,9.15,base,3.48,black,1);wins.append(door)
# Stepped silhouette fits actual crown and two outer piers. Upper faces are
# modeled from front cues; only six window axes and landmark tips measured.
# small rise near center and side piers, true 29.76m tip.
sections=[(n0,-3.35,lY,.13),(-3.35,1.55,shoulder,.05),(1.55,3.25,25.85,.16),(3.25,4.67,27.30,.23),(4.67,5.57,tipY,tipE),(5.57,6.86,27.30,.23),(6.86,8.25,25.93,.16),(8.25,13.24,shoulder,.05),(13.24,n1,rY,.13)]
# Front surface cells separate windows and entrance. Vary depth by crown
# and keep only up to its local height. Recess individually inside each cell.
for a,b,hi,e in sections:
 us=sorted(set([a,b]+[v for w in wins for v in w[:2] if a<v<b]));ys=sorted(set([base,hi]+[v for w in wins for v in w[2:4] if base<v<hi]))
 for u,v in zip(us[:-1],us[1:]):
  for l,h in zip(ys[:-1],ys[1:]):
   if any(w[0]<(u+v)/2<w[1] and w[2]<(l+h)/2<w[3] for w in wins):continue
   wall('solid front masonry',stone,u,v,l,h,e)
 # top and rear side, actual shoulder height but inferred unseen depths.
 depth=-10.15 if hi<shoulder+.5 else -4.2
 # Front body connected to retained rear at height shoulder.
 poly('solid front roof',roof,[W(e,a,hi),W(depth,a,hi),W(depth,b,hi),W(e,b,hi)])
 if hi>shoulder+.05:
  wall('stepped rear masonry',side,a,b,shoulder,hi,depth)
# Full outer side faces and roof behind high step masses. No modeled
# extra windows on unobserved rear sides.
for x,h in [(n0,lY),(n1,rY)]:
 poly('solid side facade',side,[W(.13,x,base),W(.13,x,h),W(-10.15,x,min(h,shoulder)),W(-10.15,x,base)])
for i in range(len(sections)-1):
 a,b,h,e=sections[i];A,B,H,ee=sections[i+1]
 if abs(h-H)>.05:poly('physical crown step side',side,[W(max(e,ee),b,min(h,H)),W(max(e,ee),b,max(h,H)),W(-4.2,b,max(h,H)),W(-4.2,b,min(h,H))])
# Between new front body and retained mapped rear, taper small plan mismatch.
poly('north rear connection',side,[W(-10.1,n1,base),W(-10.1,n1,shoulder),W(-14.,11.9,shoulder),W(-14.,11.9,base)])
poly('south rear connection',side,[W(-10.1,n0,base),W(-10.1,n0,shoulder),W(-14.,-11.8,shoulder),W(-14.,-11.8,base)])
poly('rear connection roof',roof,[W(-10.1,n0,shoulder),W(-10.1,n1,shoulder),W(-14,11.9,shoulder),W(-14,-11.8,shoulder)])
# Window reveals follow the section surface at each actual opening center;
# split across step boundaries if necessary.
for i,w in enumerate(wins):
 a,b,lo,hi,ma,div=w
 for l,h,top,e in sections:
  A=max(a,l);B=min(b,h)
  if B>A+1e-4 and hi<=top+.001:
   recess('opening '+str(i),ma,A,B,lo,hi,e,.40 if w!=door else .65,div if w!=door else 1)
# Thin stone pilasters and cornice trim add real parallax rather than broad
# flat pasted surfaces. Keep trim out of the actual window openings.
for x in [-3.85,.85,2.7,5.08,7.45,12.9]:
 box('modeled vertical relief',trim,.24,.36,x-.066,x+.066,3.6,19.6 if x<1.5 or x>8.3 else 25.55)
for l,b,hi,e in sections:
 box('roof coping',trim,e-.12,e+.09,l,b,hi-.12,hi)
# Door jambs, polished lintel and actual sign/bronze bars from source texture.
for x in [door[0],door[1]]:box('entrance dark granite jamb',black,.1,.33,x-.28,x+.28,base,door[3]+.18)
box('entrance lintel',black,.1,.36,door[0]-.28,door[1]+.28,door[3]-.55,door[3]+.18)
for x in np.linspace(door[0]+.8,door[1]-.8,8):box('bronze vertical gate ornament',gold,-.02,.055,x-.027,x+.027,-1.7,2.0)
# Real pole top position, lower pole origin inferred within stone crown.
def cylinder(name,P,Q,rad,ma):
 A=Vector(P);B=Vector(Q);delta=B-A;bpy.ops.mesh.primitive_cylinder_add(vertices=10,radius=rad,depth=delta.length,location=(A+B)/2);o=bpy.context.object;o.name=name;o.rotation_euler=delta.to_track_quat('Z','Y').to_euler();o.data.materials.append(ma)
cylinder('landmark 178405872 part 700 measured flag pole',W(flagE,flagN,tipY-1.1),W(flagE,flagN,flagY),.035,metal)
for (label,mn),v in V.items():
 me=bpy.data.meshes.new('700 '+label);me.from_pydata(v,[],F[(label,mn)]);me.update();o=bpy.data.objects.new('landmark 178405872 part 700 '+label,me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[mn]);o.pass_index=7001
rep={'measuredFacadeWidthM':float(n1-n0),'measuredMainWindowAxes':len(r['windowAxesAlongM']),'otherFrontWindowAxesInferredFromPhoto':2,'physicalOpeningCount':len(wins),'centralTipHeightM':tipY,'flagPoleTopHeightM':flagY,'sidePierTopHeightsM':[lY,rY],'rearMappedVolumeRetained':True,'oldFacadeObjectsHidden':oldFacades,'physicalMeshBatches':len(V),'physicalFaces':sum(map(len,F.values())),'limits':'Measured front window axes and landmark crown/flag. Opening widths, repeat lower rows, depth and rear join inferred from photographs and mapped footprint. Mode-specific actual source textures, not unseen scans.'}
(d/'scene-700-report-public.json').write_text(json.dumps(rep,indent=2));print('700',rep,flush=True)
