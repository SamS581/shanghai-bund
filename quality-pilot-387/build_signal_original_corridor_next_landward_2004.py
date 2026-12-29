"""Regional original-capture landward extension: training projection-backed
pavement, source-supported hedge alignment, approximate foliage and stone/
timber benches. Preserve global scenes and previous refined regional base."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material']
def build(photo_gain=1.0):
 D=json.load(open(R/'original-corridor-next-landward-extension-private.json'));H=json.load(open(R/'original-corridor-next-hedge-fit-private.json'));P=json.load(open(R/'original-corridor-next-bench-fits-private.json'));V=np.asarray(D['vertices']);F=[list(reversed(f)) for f in D['faces']];ss=np.asarray(H['stations']);front=np.asarray(H['front']);u=np.asarray(H['outwardLand']);u=np.c_[u,np.zeros(len(u))];f=np.gradient(front,axis=0);f[:,2]=0.;f/=np.linalg.norm(f,axis=1,keepdims=True)
 original=bpy.data.materials.get('2004 next corridor corridor observed physical deck');assert original is not None
 mat=original.copy();mat.name='2004 next corridor source-supported landward extension stone';nodes=mat.node_tree.nodes
 for node in nodes:
  if node.type=='MATH' and node.operation=='MULTIPLY' and not node.inputs[1].is_linked and abs(node.inputs[1].default_value-.78)<1e-4:node.inputs[1].default_value*=photo_gain
 for n in nodes:
  if n.type=='TEX_IMAGE' and n.image:
   if 'original-corridor-next-refined-deck-source-atlas' in n.image.name:
    n.image=bpy.data.images.load(str(R/'original-corridor-next-landward-extension-source-atlas-private.jpg'),check_existing=True);n.image.pack()
   elif 'original-corridor-next-refined-deck-source-mask' in n.image.name:
    n.image=bpy.data.images.load(str(R/'original-corridor-next-landward-extension-source-mask-private.png'),check_existing=True);n.image.colorspace_settings.name='Non-Color';n.image.pack()
 o=mesh('2004 next corridor regional landward extension paving',V,F,mat)
 for name,co in [('original corridor native source atlas',D['uv']),('1811 slab metric coordinates',D['metricUV']),('continuous physical wall coordinates',D['uv'])]:
  uv=o.data.uv_layers.new(name=name);a=np.asarray(co,np.float32);uv.data.foreach_set('uv',a[[l.vertex_index for l in o.data.loops]].ravel())
 # physically connected source-colored foliage front and top, with tiny
 # irregular leaf facets and natural surface noise, not rigid green cubes.
 def hedge_mat(part):
  m=material('2004 next corridor hedge '+part+' source color',(.035,.055,.013),.72);nt=m.node_tree;N,L=nt.nodes,nt.links;p=N.get('Principled BSDF');uv=N.new('ShaderNodeUVMap');uv.uv_map='hedge source UV';I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/f'original-corridor-next-hedge-{part}-atlas-private.jpg'),check_existing=True);I.image.pack();I.extension='CLIP';L.new(uv.outputs[0],I.inputs['Vector']);Q=N.new('ShaderNodeTexImage');Q.image=bpy.data.images.load(str(R/f'original-corridor-next-hedge-{part}-mask-private.png'),check_existing=True);Q.image.colorspace_settings.name='Non-Color';Q.image.pack();Q.extension='CLIP';L.new(uv.outputs[0],Q.inputs['Vector'])
  T=N.new('ShaderNodeTexCoord');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=38;noise.inputs['Detail'].default_value=4;L.new(T.outputs['Object'],noise.inputs[0]);r=N.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.012,.025,.004,1);r.color_ramp.elements[1].color=(.085,.13,.021,1);L.new(noise.outputs['Fac'],r.inputs[0]);mix=N.new('ShaderNodeMixRGB');fac=N.new('ShaderNodeMath');fac.operation='MULTIPLY';fac.inputs[1].default_value=.63;L.new(Q.outputs[0],fac.inputs[0]);L.new(fac.outputs[0],mix.inputs[0]);L.new(r.outputs[0],mix.inputs[1]);L.new(I.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],p.inputs['Base Color'])
  b=N.new('ShaderNodeBump');b.inputs['Strength'].default_value=.48;b.inputs['Distance'].default_value=.05;L.new(noise.outputs['Fac'],b.inputs['Height']);L.new(b.outputs[0],p.inputs['Normal']);return m
 rng=np.random.default_rng(1199);n=len(front);height=H['heightM'];width=H['widthM'];z=np.array([0,0,1.]);steps=15
 for part in ('front','top','back'):
  vv=[];uv=[];ff=[]
  for i in range(n):
   for j in range(steps):
    t=j/(steps-1);noise=.018*np.sin(i*2.7+j*3.1)+.012*rng.normal()
    if part=='front':a=front[i]+z*(.10+t*(height-.10))-u[i]*noise
    elif part=='top':a=front[i]+u[i]*(width*t)+z*(height+noise)
    else:a=front[i]+u[i]*width+z*(.10+t*(height-.10))+u[i]*noise
    vv.append(a);uv.append(((ss[i]-ss[0])/(ss[-1]-ss[0]),t))
  for i in range(n-1):
   for j in range(steps-1):
    a=i*steps+j;ff.append([a,a+steps,a+steps+1,a+1] if part!='back' else [a,a+1,a+steps+1,a+steps])
  mo=mesh('2004 next corridor continuous hedge '+part,vv,ff,hedge_mat('front' if part=='back' else part));uvl=mo.data.uv_layers.new(name='hedge source UV');uvar=np.asarray(uv,np.float32);uvl.data.foreach_set('uv',uvar[[l.vertex_index for l in mo.data.loops]].ravel())
 # Dense small paired leaf facets, combined in a single mesh. Source
 # alignment and color texture are real evidence, leaf shape is modeled.
 leafm=[material('2004 next corridor leafy hedge tone %d'%i,c,.54)for i,c in enumerate(((.022,.045,.009),(.038,.071,.011),(.067,.104,.018),(.10,.145,.025),(.045,.065,.016)))]
 lv=[];lf=[];mi=[]
 for j in range(24000):
  st=rng.uniform(ss[0],ss[-1]);i=min(n-1,int(np.searchsorted(ss,st)));a=np.array([np.interp(st,ss,front[:,k])for k in range(3)]);d=u[i];F0=f[i]
  top=rng.random()<.48
  if top:pt=a+d*rng.uniform(.02,width-.02)+z*(height+rng.uniform(-.015,.035));N=z+F0*rng.normal(0,.35)+d*rng.normal(0,.30)
  else:pt=a+z*rng.uniform(.15,height)-d*rng.uniform(-.007,.04);N=-d+F0*rng.normal(0,.4)+z*rng.normal(0,.4)
  N/=np.linalg.norm(N);b=np.cross(N,F0);b/=max(.001,np.linalg.norm(b));a1=np.cross(b,N);theta=rng.uniform(0,2*np.pi);along=np.cos(theta)*a1+np.sin(theta)*b;side=np.cross(N,along);length=rng.uniform(.025,.065);w=rng.uniform(.010,.028);k=len(lv);lv.extend([pt-along*length*.5,pt-along*.12*length+side*w*.5,pt+along*length*.5,pt+along*.12*length-side*w*.5,pt+N*.004]);lf.extend([[k,k+1,k+4],[k+1,k+2,k+4],[k+2,k+3,k+4],[k+3,k,k+4]]);mi.extend([int(rng.integers(0,len(leafm)))]*4)
 mo=mesh('2004 next corridor dense modeled hedge leaf facets',lv,lf,leafm[0])
 for m in leafm[1:]:mo.data.materials.append(m)
 for p,k in zip(mo.data.polygons,mi):p.material_index=k
 # Dark stone base edging and stone/timber source-observed seating.
 stone=material('2004 next corridor landward bench light granite',(.39,.38,.35),.78);dark=material('2004 next corridor hedge base dark granite',(.095,.092,.081),.85)
 wood=material('2004 next corridor observed bench timber',(.28,.11,.050),.38);N,L=wood.node_tree.nodes,wood.node_tree.links;pr=N.get('Principled BSDF');tc=N.new('ShaderNodeTexCoord');vs=N.new('ShaderNodeVectorMath');vs.operation='MULTIPLY';vs.inputs[1].default_value=(3,55,18);L.new(tc.outputs['Generated'],vs.inputs[0]);noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=5;noise.inputs['Detail'].default_value=5;L.new(vs.outputs[0],noise.inputs[0]);r=N.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.13,.038,.015,1);r.color_ramp.elements[1].color=(.46,.22,.083,1);L.new(noise.outputs['Fac'],r.inputs[0]);L.new(r.outputs[0],pr.inputs['Base Color']);b=N.new('ShaderNodeBump');b.inputs['Strength'].default_value=.20;b.inputs['Distance'].default_value=.008;L.new(noise.outputs['Fac'],b.inputs['Height']);L.new(b.outputs[0],pr.inputs['Normal'])
 def box(name,center,forward,side,length,width,height,mat,bevel=.012):
  a=np.asarray(center);vs=[a+x*length/2*forward+y*width/2*side+k*height/2*z for k in (-1,1) for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))];ob=mesh(name,vs,[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],mat)
  if bevel:
   m=ob.modifiers.new('subtle bevel','BEVEL');m.width=bevel;m.segments=2
  return ob
 for i in range(0,n-2,2):
  a=front[i];b=front[i+2];forward=b-a;forward[2]=0.;ln=np.linalg.norm(forward);forward/=max(.01,ln);box('2004 next corridor hedge low retaining edge',(a+b)/2+u[i]*width/2+z*.075,forward,u[i],ln-.005,width,.15,dark,.008)
 VV=np.asarray(D['vertices']).reshape(-1,31,3);added=[]
 for j,p in enumerate(P['selected']):
  a=np.asarray(p['endpoints']);center=a.mean(0);ln=p['length'];i=int(np.argmin(np.linalg.norm(front[:,:2]-center[:2],axis=1)));offset=(center[:2]-front[i,:2])@u[i,:2]
  if not -4.5<offset<-.50:continue
  # Anchor seat center to actual extension surface by lateral interpolation;
  # maintain longitudinal direction of source-observed endpoint axis.
  d=a[1]-a[0];d[2]=0.;d/=np.linalg.norm(d);side=np.cross(z,d);side/=np.linalg.norm(side);s=VV[i,0];e=VV[i,-1];line=e-s;t=float((center[:2]-s[:2])@line[:2]/max(.01,line[:2]@line[:2]));g=float(s[2]+np.clip(t,0,1)*line[2]);center[2]=g
  # A repeated narrow seat profile inferred from source perspective.
  box('2004 next corridor observed bench stone plinth '+str(j),center+z*.19,d,side,ln-.12,.53,.38,stone,.022)
  box('2004 next corridor observed bench dark timber edge '+str(j),center+z*.395,d,side,ln,.58,.09,wood,.016)
  for k in range(5):box('2004 next corridor bench timber slat '+str(j),center+side*((k-2)*.108)+z*.447,d,side,ln-.025,.105,.038,wood,.006)
  added.append(dict(method=p['method'],lengthM=ln,height=.466))
 bpy.context.view_layer.update()
 return dict(extensionObservedAreaM2=D['supportedAreaM2'],extensionCoverage=D['supportedFraction'],hedgeLengthM=float(ss[-1]-ss[0]),hedgeSourceDepthBins=H['qualifiedBins'],modeledLeafFacets=len(lf),benches=added,limits='Source-supported ground/hedge approximation and bounded physical wood stone models. No claim that foliage or every bench is surveyed.')
