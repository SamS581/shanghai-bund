"""Original-capture remaining regional physical deck: source-backed ground,
visually confirmed triangulated shade centers with inferred stone pier bases and interpolated rail. Prior global scene
untouched. Audit bounded old overlapping generic fixtures only."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def material(name,color,rough=.7,metal=0.,emission=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1.);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal
 if emission:p.inputs['Emission Color'].default_value=(*color,1.);p.inputs['Emission Strength'].default_value=emission
 return m
def mesh(name,V,F,mat):
 m=bpy.data.meshes.new(name);m.from_pydata(np.asarray(V).tolist(),[],F);m.update();o=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(o);m.materials.append(mat);return o
def tubes(name,segments,mat,steps=10):
 V=[];F=[]
 for a,b,r0,r1 in segments:
  a=np.array(a);b=np.array(b);d=b-a;L=np.linalg.norm(d)
  if L<.001:continue
  d/=L;up=np.array([0.,0.,1.]) if abs(d[2])<.9 else np.array([1.,0.,0.]);u=np.cross(d,up);u/=np.linalg.norm(u);v=np.cross(d,u);start=len(V);ang=np.arange(steps)*2*np.pi/steps;circle=np.cos(ang)[:,None]*u+np.sin(ang)[:,None]*v
  V.extend((a+r0*circle).tolist()+ (b+r1*circle).tolist())
  F.extend([[start+i,start+(i+1)%steps,start+(i+1)%steps+steps,start+i+steps]for i in range(steps)]);F.extend([[start+i for i in range(steps-1,-1,-1)],[start+steps+i for i in range(steps)]])
 o=mesh(name,V,F,mat)
 for p in o.data.polygons:p.use_smooth=len(p.vertices)==4
 return o
def build(region):
 assert region in ("fifth","sixth")
 D=json.load(open(R/f'original-corridor-{region}-refined-deck-private.json'));V=np.asarray(D['vertices']);F=[list(reversed(f)) for f in D['faces']]
 old=bpy.data.materials.get('1811 native granite slab material')
 if old is None:
  old=next((m for m in bpy.data.materials if m.name.startswith('1811 native granite slab material')),None)
 mat=old.copy() if old is not None else material('original capture granite fallback',(.26,.26,.25),.74)
 mat.name=f'2004 {region} corridor corridor observed physical deck'
 N,L=mat.node_tree.nodes,mat.node_tree.links
 # Existing measured slab relief; disable unrelated old stripe selection
 # before mapping new source-backed color. Keep all other material details.
 for name in ('Mix (Legacy)','Mix (Legacy).003','Mix (Legacy).004'):
  n=N.get(name)
  if n and n.type=='MIX_RGB':
   for l in list(n.inputs[0].links):L.remove(l)
   n.inputs[0].default_value=0.
 U=N.new('ShaderNodeUVMap');U.uv_map='original corridor native source atlas'
 I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/f'original-corridor-{region}-refined-deck-source-atlas-private.jpg'),check_existing=True);I.image.pack();I.extension='CLIP';L.new(U.outputs[0],I.inputs['Vector'])
 M=N.new('ShaderNodeTexImage');M.image=bpy.data.images.load(str(R/f'original-corridor-{region}-refined-deck-source-mask-private.png'),check_existing=True);M.image.colorspace_settings.name='Non-Color';M.image.pack();M.extension='CLIP';L.new(U.outputs[0],M.inputs['Vector'])
 fac=N.new('ShaderNodeMath');fac.operation='MULTIPLY';fac.inputs[1].default_value=.78;L.new(M.outputs['Color'],fac.inputs[0])
 for p in (n for n in N if n.type=='BSDF_PRINCIPLED'):
  c=p.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');L.new(fac.outputs[0],mix.inputs[0]);L.new(I.outputs['Color'],mix.inputs[2])
  if c.is_linked:L.new(c.links[0].from_socket,mix.inputs[1])
  else:mix.inputs[1].default_value=c.default_value
  L.new(mix.outputs[0],c)
 o=mesh(f'2004 {region} corridor corridor refined upper promenade paving',V,F,mat);assert np.median([p.normal.z for p in o.data.polygons])>.85
 for name,co in [('original corridor native source atlas',D['uv']),('1811 slab metric coordinates',D['metricUV']),('continuous physical wall coordinates',D['uv'])]:
  uv=o.data.uv_layers.new(name=name);a=np.asarray(co,np.float32);uv.data.foreach_set('uv',a[[l.vertex_index for l in o.data.loops]].ravel())
 # Skirt closes the observed raised deck to the existing terrain datum.
 stone=material(f'2004 {region} corridor pilot modeled retaining granite',(.29,.28,.25),.78);sv=[];sf=[]
 for e in ('shore','landedge'):
  E=np.asarray(D[e]);start=len(sv)
  for a in E:
   sv.extend([a.tolist(),[a[0],a[1],-3.45]])
  for i in range(len(E)-1):sf.append([start+2*i,start+2*i+1,start+2*i+3,start+2*i+2])
 for i in (0,-1):
  a=np.array(D['shore'][i]);b=np.array(D['landedge'][i]);start=len(sv);sv.extend([a.tolist(),[a[0],a[1],-3.45],[b[0],b[1],-3.45],b.tolist()]);sf.append([start,start+1,start+2,start+3])
 mesh(f'2004 {region} corridor corridor refined retaining skirt inferred',sv,sf,stone)
 # Recovered pier cap and shade centers (separate source training tracks).
 P=json.load(open(R/f'original-corridor-{region}-pier-selected-private.json'))
 rail=np.asarray(D['rail']);shore=np.asarray(D['shore']);land=np.asarray(D['landedge']);ss=np.linspace(D['stationStart'],D['stationEnd'],len(rail));u=shore-rail;u[:,2]=0.;u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),.001)
 f=np.gradient(rail,axis=0);f[:,2]=0.;f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),.001)
 stone=material(f'2004 {region} corridor measured pier limestone appearance',(.43,.42,.38),.80)
 n=stone.node_tree.nodes;l=stone.node_tree.links;p=n.get('Principled BSDF');t=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=34;noise.inputs['Detail'].default_value=3.0;l.new(t.outputs['Object'],noise.inputs[0]);ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.27,.26,.23,1);ramp.color_ramp.elements[1].color=(.55,.53,.48,1);l.new(noise.outputs['Fac'],ramp.inputs[0]);l.new(ramp.outputs[0],p.inputs['Base Color']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.14;bump.inputs['Distance'].default_value=.015;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],p.inputs['Normal'])
 seam=material(f'2004 {region} corridor limestone joints',(.22,.21,.19),.9);dark=material(f'2004 {region} corridor painted steel rail and masts',(.025,.027,.028),.34,.4);cablemat=material(f'2004 {region} corridor thin metal tension rails',(.12,.13,.13),.34,.68)
 glass=material(f'2004 {region} corridor warm lantern frosted diffuser',(.83,.64,.27),.46,.0,2.1)
 def box(name,center,forward,side,length,width,height,mat,bevel=.012):
  z=np.array([0.,0.,1.]);a=np.asarray(center);vs=[a+x*length/2*forward+y*width/2*side+k*height/2*z for k in (-1,1) for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))];o=mesh(name,vs,[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],mat)
  if bevel:
   m=o.modifiers.new('subtle stone edge chamfer','BEVEL');m.width=bevel;m.segments=2
  return o
 shafts=[];shades=[];caps=[];mappings=[];pierRanges=[];attachments=[]
 for p in P:
  a=np.asarray(p['base']['world']);b=np.asarray(p['shade']['world']);st=p['base']['station'];i=int(np.argmin(abs(ss-st)))
  # Axis comes from a measured shade and an inferred vertical base. Use measured ground at axis.
  g=rail[i,2];height=a[2]-g;assert .65<height<1.85
  if height>1.50:height=1.50;a[2]=g+height  # bounded inferred cap; shade remains measured
  z=np.array([0,0,1.]);a0=np.array([a[0],a[1],g]);forward=f[i];side=u[i]
  # Stone cap observed 1.4–1.8m long and 0.3–0.6m deep in four training views.
  # Use repeatable 1.52m body, cap 1.67x.52m; dimensions estimated, not survey.
  for row in (0,1):
   hh=(height-.10)/2
   for k in (-1,1):
    center=a0+z*(hh*(row+.5))+k*forward*.381
    box(f'2004 {region} corridor pier '+p['name']+' stone block',center,forward,side,.756,.45,hh-.008,stone,.01)
  box(f'2004 {region} corridor pier '+p['name']+' stone cap',a-z*.045,forward,side,1.67,.54,.09,stone,.016)
  # Mast foot and physical tapered, softly curved glass, centered on tracked shade.
  box(f'2004 {region} corridor pier '+p['name']+' mast foot',a+z*.019,forward,side,.27,.25,.038,stone,.009)
  v=b-a;v/=np.linalg.norm(v);bottom=b-v*.38;top=b+v*.34
  shafts.extend([(a+z*.04,a+v*.20,.065,.048),(a+v*.20,bottom-v*.14,.048,.036),(bottom-v*.14,bottom,.036,.075)])
  shades.extend([(bottom,b-v*.20,.075,.126),(b-v*.20,b+v*.10,.126,.17),(b+v*.10,top,.17,.185)])
  caps.extend([(top,top+v*.06,.199,.158),(top+v*.06,top+v*.13,.158,.08),(top+v*.13,top+v*.155,.08,.008)])
  lamp=bpy.data.lights.new(f'2004 {region} corridor tracked dusk lantern '+p['name'],'POINT');lamp.energy=32;lamp.color=(1.,.80,.48);lamp.shadow_soft_size=.19;lo=bpy.data.objects.new(lamp.name,lamp);bpy.context.collection.objects.link(lo);lo.location=Vector(b)
  pierRanges.append((st-.70,st+.70));attachments.extend([(st-.70,a0-forward*.74),(st+.70,a0+forward*.74)]);mappings.append({'name':p['name'],'station':st,'midHeight':float(height),'baseViews':len(p['base']['rows']),'baseMethod':p['baseMethod'],'shadeViews':len(p['shade']['rows'])})
 tubes(f'2004 {region} corridor tracked lantern masts',shafts,dark,16);tubes(f'2004 {region} corridor tracked tapered frosted shades',shades,glass,24);tubes(f'2004 {region} corridor tracked curved caps',caps,dark,24)
 # Curve follows source projected traces and pier axes; omit rail within piers.
 # Low stone curb and seams, flat thick cap rail and fine tension bars.
 def at(st):
  a=np.array([np.interp(st,ss,rail[:,k])for k in range(3)]);d=np.array([np.interp(st,ss,u[:,k])for k in range(3)]);d[2]=0;d/=np.linalg.norm(d)
  # Ensure each modeled rail end meets its inferred stone pier body instead
  # of floating across the slight offset from the measured shade axis.
  if attachments:
   s0,target=min(attachments,key=lambda q:abs(q[0]-st));t=max(0.,1.-abs(st-s0)/1.2);a[:2]=(1-t)*a[:2]+t*np.asarray(target)[:2]
  return a,d
 def blocked(st):return any(lo<st<hi for lo,hi in pierRanges)
 sample=np.unique(np.r_[np.arange(ss[0],ss[-1],.20),ss[-1],[q for rr in pierRanges for q in rr if ss[0]<q<ss[-1]]]);thick=[];wires=[];posts=[]
 for x,y in zip(sample[:-1],sample[1:]):
  mid=(x+y)/2
  if blocked(mid):continue
  a,ua=at(x);b,ub=at(y);z=np.array([0,0,1.])
  for h,rad in ((.97,.034),(.26,.018)):
   thick.append((a+ua*(.15*h)+z*h,b+ub*(.15*h)+z*h,rad,rad))
  for h in np.arange(.31,.91,.085):wires.append((a+ua*(.15*h)+z*h,b+ub*(.15*h)+z*h,.009,.009))
 for st in np.arange(ss[0],ss[-1],1.45):
  if blocked(st):continue
  a,ua=at(st);posts.append((a+[0,0,.19],a+ua*.15+[0,0,.97],.025,.028))
 # Continuous stone curb: combine disjoint beveled units into a single
 # mesh instead of hundreds of separate dependency-graph objects.
 cv=[];cf=[];cuts=np.unique(np.r_[np.arange(ss[0],ss[-1],.65),ss[-1],[q for rr in pierRanges for q in rr if ss[0]<q<ss[-1]]]);Z=np.array([0.,0.,1.])
 for x,y in zip(cuts[:-1],cuts[1:]):
  if blocked((x+y)/2):continue
  a,ua=at(x);b,ub=at(y);w=b-a;w[2]=0;length=np.linalg.norm(w);w/=max(.001,length);side=(ua+ub)/2;side/=np.linalg.norm(side)
  if length<=.025:continue
  c=(a+b)/2+Z*.11;k=len(cv)
  cv.extend([c+i*(length-.007)/2*w+j*.18*side+h*.11*Z for h in (-1,1) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))])
  cf.extend([[k+v for v in face]for face in [[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]])
 if cv:
  curb=mesh(f'2004 {region} corridor modeled curved stone curb',cv,cf,stone);m=curb.modifiers.new('subtle stone edge chamfer','BEVEL');m.width=.008;m.segments=2
 tubes(f'2004 {region} corridor bowed railing top and lower rails',thick,dark,12);tubes(f'2004 {region} corridor bowed railing horizontal tension lines',wires,cablemat,8);tubes(f'2004 {region} corridor angled railing uprights',posts,dark,10)
 # No previous generic props removed until source-specific visibility audit.
 hidden=[];moved=[]
 bpy.context.view_layer.update()
 return dict(lengthM=D['physicalContextLengthM'],observedAtlasLengthM=D['observedAtlasLengthM'],sourceSupportedAreaM2=D['supportedAreaM2'],triangulatedShadeCenters=len(P),triangulatedPiers=sum(not q["base"].get("inferred",False) for q in P),inferredPierBases=sum(q["base"].get("inferred",False) for q in P),bowedBays=0,explicitPierRailAttachments=len(attachments),railPosts=len(posts),hiddenOldFixtures=hidden,movedOldVisitors=moved,pierTracks=mappings,limits=D['limits'])
