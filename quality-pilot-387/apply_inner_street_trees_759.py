"""Three manually triangulated inner-street trunk bases, actual source
crown extent approximate. Physical partly leafless autumn plane-tree
analogues, no unvalidated automatic roadside candidates. Includes fine
branches and sparse individual leaves, exact botanical appearance inferred."""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/street-tree-rows-754';R=json.load(open(p/'triangulated-trunk-757-private.json'));rng=np.random.default_rng(759)
bark=bpy.data.materials.new('759 plane-tree bark analogue');bark.use_nodes=True;n=bark.node_tree.nodes;l=bark.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.89;t=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=28.;noise.inputs['Detail'].default_value=4;l.new(t.outputs['Object'],noise.inputs['Vector']);rr=n.new('ShaderNodeValToRGB');rr.color_ramp.elements[0].color=(.025,.018,.013,1);rr.color_ramp.elements[1].color=(.15,.12,.085,1);l.new(noise.outputs['Fac'],rr.inputs[0]);l.new(rr.outputs['Color'],bs.inputs['Base Color']);b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.45;b.inputs['Distance'].default_value=.015;l.new(noise.outputs['Fac'],b.inputs['Height']);l.new(b.outputs[0],bs.inputs['Normal'])
mats=[bark]
for i,c in enumerate([(.10,.073,.017),(.17,.095,.021),(.075,.061,.012),(.045,.048,.014),(.21,.133,.028)]):
 m=bpy.data.materials.new('759 sparse autumn leaf '+str(i));m.use_nodes=True;s=m.node_tree.nodes.get('Principled BSDF');s.inputs['Base Color'].default_value=(*c,1);s.inputs['Roughness'].default_value=.79;mats.append(m)
V=[];F=[];I=[]
def cyl(a,b,r0,r1,segments=7):
 a=np.asarray(a);b=np.asarray(b);n=b-a;ll=np.linalg.norm(n)
 if ll<.001:return
 n/=ll;u=np.cross(n,[0,0,1] if abs(n[2])<.9 else [1,0,0]);u/=np.linalg.norm(u);v=np.cross(n,u);k=len(V)
 for P,r in [(a,r0),(b,r1)]:
  for i in range(segments):
   t=i*2*np.pi/segments;V.append(P+r*(u*np.cos(t)+v*np.sin(t)))
 for i in range(segments):F.append((k+i,k+(i+1)%segments,k+segments+(i+1)%segments,k+segments+i));I.append(0)
def twig(a,v,l,r,depth):
 q=a+v*l*.48;w=v+np.array([rng.normal(0,.16),rng.normal(0,.16),rng.uniform(.02,.30)]);w/=np.linalg.norm(w);b=q+w*l*.52;cyl(a,q,r,r*.72,7 if r>.025 else 5);cyl(q,b,r*.72,max(.004,r*.28),7 if r>.025 else 5)
 if depth:
  for j in range(3):
   t=rng.uniform(0,2*np.pi);u=w*.55+np.array([np.cos(t)*.65,np.sin(t)*.65,rng.uniform(.10,.57)]);u/=np.linalg.norm(u);twig(q+(b-q)*rng.uniform(.15,.9),u,l*rng.uniform(.38,.60),r*.43,depth-1)
 else:
  # Different twig groups carry different sparse autumn leaf density.
  if rng.random()<.58:
   for i in range(int(rng.integers(8,22))):
    C=q+(b-q)*rng.random()+rng.normal(0,.09,3);N=rng.normal(size=3);N/=np.linalg.norm(N);u=rng.normal(size=3);u-=N*(N@u);u/=np.linalg.norm(u);v=np.cross(N,u);length=rng.uniform(.065,.115);width=length*rng.uniform(.45,.75);k=len(V);V.extend([C-u*length/2,C-u*length*.2-v*width/2,C+u*length*.5,C+u*length*.2+v*width/2,C+N*.01]);j=int(rng.integers(1,6));F.extend([(k,k+1,k+4),(k+1,k+2,k+4),(k+2,k+3,k+4),(k+3,k,k+4)]);I.extend([j]*4)
for i,h,rad in [(3,6.34,.17),(4,6.04,.15),(5,6.74,.21)]:
 q=R[i];assert q['acceptedForFurtherValidation'];x,y,z=q['baseWorldM'];base=np.array([x,-z,y]);# roots visually supported, slight branching lean inferred
 off=np.array([rng.uniform(-.13,.13),rng.uniform(-.10,.10),0.]);P=base;prev=rad
 for j in range(1,9):
  t=j/8;Q=base+np.array([0,0,h*.66*t])+off*t*t;rr=rad*(1-.87*t);cyl(P,Q,prev,rr,10);P=Q;prev=rr
 for k in range(10):
  frac=.34+.37*k/9;A=base+np.array([0,0,h*frac])+off*frac*frac;ang=k*2.39996+rng.uniform(-.35,.35);theta=rng.uniform(.52,1.05);u=np.array([np.sin(theta)*np.cos(ang),np.sin(theta)*np.sin(ang),np.cos(theta)]);twig(A,u,h*rng.uniform(.23,.38),rad*rng.uniform(.31,.52),3)
me=bpy.data.meshes.new('759 sparse physical inner street tree meshes');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('759 three source-aligned inner street trees',me);bpy.context.collection.objects.link(o)
for m in mats:me.materials.append(m)
for f,m in zip(me.polygons,I):f.material_index=m;f.use_smooth=True
rep={'triangulatedBaseCount':3,'modeledCrownHeightsM':[6.34,6.04,6.74],'physicalFaces':len(F),'vertices':len(V),'limits':'Three manually matched training bases with low two-view reprojection error; other source projection visually checked, crown heights are approximate source silhouettes, exact branch and foliage geometry inferred. No automatic ambiguous lamp-tree candidates selected.'};(p/'inner-tree-759-public.json').write_text(json.dumps(rep,indent=2));print('759',rep,flush=True)
