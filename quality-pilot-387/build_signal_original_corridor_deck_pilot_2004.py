"""Fixed original-capture 40 m physical deck pilot. Source-derived surface
and texture mask; conservative river fence position from training depth,
modeled rail profile/stone apron and two source pole-cluster lamp locations.
No navigation or old city object is removed."""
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
def build():
 D=json.load(open(R/'original-corridor-deck-context-pilot-private.json'));V=np.asarray(D['vertices']);F=[list(reversed(f)) for f in D['faces']]
 old=bpy.data.materials.get('1811 native granite slab material')
 if old is None:
  old=next((m for m in bpy.data.materials if m.name.startswith('1811 native granite slab material')),None)
 mat=old.copy() if old is not None else material('original capture granite fallback',(.26,.26,.25),.74)
 mat.name='2004 original corridor observed physical deck'
 N,L=mat.node_tree.nodes,mat.node_tree.links
 # Existing measured slab relief; disable unrelated old stripe selection
 # before mapping new source-backed color. Keep all other material details.
 for name in ('Mix (Legacy)','Mix (Legacy).003','Mix (Legacy).004'):
  n=N.get(name)
  if n and n.type=='MIX_RGB':
   for l in list(n.inputs[0].links):L.remove(l)
   n.inputs[0].default_value=0.
 U=N.new('ShaderNodeUVMap');U.uv_map='original corridor native source atlas'
 I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/'original-corridor-deck-pilot-source-atlas-private.jpg'),check_existing=True);I.image.pack();I.extension='CLIP';L.new(U.outputs[0],I.inputs['Vector'])
 M=N.new('ShaderNodeTexImage');M.image=bpy.data.images.load(str(R/'original-corridor-deck-pilot-source-mask-private.png'),check_existing=True);M.image.colorspace_settings.name='Non-Color';M.image.pack();M.extension='CLIP';L.new(U.outputs[0],M.inputs['Vector'])
 fac=N.new('ShaderNodeMath');fac.operation='MULTIPLY';fac.inputs[1].default_value=.78;L.new(M.outputs['Color'],fac.inputs[0])
 for p in (n for n in N if n.type=='BSDF_PRINCIPLED'):
  c=p.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');L.new(fac.outputs[0],mix.inputs[0]);L.new(I.outputs['Color'],mix.inputs[2])
  if c.is_linked:L.new(c.links[0].from_socket,mix.inputs[1])
  else:mix.inputs[1].default_value=c.default_value
  L.new(mix.outputs[0],c)
 o=mesh('2004 original corridor upper promenade paving pilot',V,F,mat);assert np.median([p.normal.z for p in o.data.polygons])>.85
 for name,co in [('original corridor native source atlas',D['uv']),('1811 slab metric coordinates',D['metricUV']),('continuous physical wall coordinates',D['uv'])]:
  uv=o.data.uv_layers.new(name=name);a=np.asarray(co,np.float32);uv.data.foreach_set('uv',a[[l.vertex_index for l in o.data.loops]].ravel())
 # Skirt closes the observed raised deck to the existing terrain datum.
 stone=material('2004 original pilot modeled retaining granite',(.29,.28,.25),.78);sv=[];sf=[]
 for e in ('shore','landedge'):
  E=np.asarray(D[e]);start=len(sv)
  for a in E:
   sv.extend([a.tolist(),[a[0],a[1],-3.45]])
  for i in range(len(E)-1):sf.append([start+2*i,start+2*i+1,start+2*i+3,start+2*i+2])
 for i in (0,-1):
  a=np.array(D['shore'][i]);b=np.array(D['landedge'][i]);start=len(sv);sv.extend([a.tolist(),[a[0],a[1],-3.45],[b[0],b[1],-3.45],b.tolist()]);sf.append([start,start+1,start+2,start+3])
 mesh('2004 original corridor deck retaining skirt inferred',sv,sf,stone)
 # Rail alignment from three corroborated source fence/pole clusters;
 # geometry/profile dimensions are photo-informed estimates.
 rail=np.array(D['rail']);shore=np.array(D['shore']);outward=shore-rail;outward[:,2]=0;outward/=np.maximum(np.linalg.norm(outward,axis=1,keepdims=True),.001)
 dark=material('2004 original pilot blackened steel railing',(.035,.035,.038),.33,.68);seg=[]
 for h,radius in ((.22,.013),(.40,.012),(.58,.012),(.76,.012),(.96,.014),(1.24,.033)):
  line=rail+outward*(.17*h/1.24)+np.array([0,0,h])
  for a,b in zip(line[:-1],line[1:]):seg.append((a,b,radius,radius))
 s=np.linspace(D['stationStart'],D['stationEnd'],len(rail));posts=np.arange(D['stationStart'],D['stationEnd']+.1,2.1)
 for st in posts:
  i=min(len(rail)-1,int(np.argmin(abs(s-st))));a=rail[i]+[0,0,.10];b=rail[i]+outward[i]*.17+[0,0,1.24];seg.append((a,b,.027,.027))
 tubes('2004 original corridor photo-informed continuous rail',seg,dark,10)
 # Two corroborated pole clusters. Use source-like tapered fixtures,
 # original photographs support placement but not exact dimensions.
 lamps=json.load(open(R/'original-corridor-pilot-lamp-clusters-private.json'))['stations'];glass=material('2004 original pilot warm lantern diffuser',(.84,.72,.42),.50,0.,2.8);mast=[];shade=[];cap=[]
 for d in lamps:
  i=min(len(rail)-1,int(np.argmin(abs(s-d['station']))));a=rail[i]-outward[i]*.14
  mast.append((a+[0,0,.03],a+[0,0,2.85],.085,.035));shade.append((a+[0,0,2.85],a+[0,0,3.35],.105,.195));cap.append((a+[0,0,3.35],a+[0,0,3.42],.22,.16))
  l=bpy.data.lights.new('2004 original pilot local dusk fixture','POINT');l.energy=35;l.color=(1.,.80,.49);l.shadow_soft_size=.22;lo=bpy.data.objects.new(l.name,l);bpy.context.collection.objects.link(lo);lo.location=Vector(a+[0,0,3.12])
 tubes('2004 original pilot source-cluster lamp masts',mast,dark,16);tubes('2004 original pilot modeled warm shades',shade,glass,16);tubes('2004 original pilot shade caps',cap,dark,16)
 bpy.context.view_layer.update()
 return dict(lengthM=D['physicalContextLengthM'],observedAtlasLengthM=D['observedAtlasLengthM'],sourceSupportedAreaM2=D['supportedAreaM2'],vertices=len(V),faces=len(F),railPosts=len(posts),lampSourceClusters=len(lamps),geometryLimit=D['limits'])
