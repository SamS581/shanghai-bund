"""Approximate real-tree attachment and branch silhouettes around observed
low-vegetation clusters behind the source-visible parapet. Source peaks are
measured; roots, branching and bark profile modeled, not exact scans."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material']
def build():
 D=json.load(open(R/'original-corridor-third-trunk-constraints-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();rng=np.random.default_rng(1218);V=[];F=[];count=0
 def taper(points,radii,n=12):
  pts=np.asarray(points);k=len(V);rings=[]
  for j,p in enumerate(pts):
   axis=pts[min(j+1,len(pts)-1)]-pts[max(0,j-1)];axis/=max(np.linalg.norm(axis),.001);t=np.cross(axis,[0,1,0]);t/=max(np.linalg.norm(t),.001);b=np.cross(axis,t)
   ring=[p+(t*np.cos(a)+b*np.sin(a))*radii[j]*rng.uniform(.88,1.12) for a in np.linspace(0,2*np.pi,n,endpoint=False)];rings.append(ring)
  V.extend(np.asarray(rings).reshape(-1,3).tolist())
  for j in range(len(pts)-1):
   for a in range(n):F.append([k+j*n+a,k+j*n+(a+1)%n,k+(j+1)*n+(a+1)%n,k+(j+1)*n+a])
  F.append([k+(len(pts)-1)*n+a for a in range(n)])
 for q in D['trunks']:
  p=np.asarray(q['sourcePeak']);pos=Vector(p-np.array([0,0,.2]));ground=None
  for _ in range(20):
   ok,l,n,i,obj,m=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=8)
   if not ok:break
   if n.z>.66 and not any(k in obj.name.lower()for k in ('leaf','foliage','canopy','visitor','wall','building','roof','tree')):ground=np.array(l);break
   pos=l+Vector((0,0,-.025))
  if ground is None or p[2]-ground[2]<.7 or p[2]-ground[2]>5.0:continue
  center=ground+.08*np.array([0,0,1]);height=p[2]-center[2];mid=center*.52+p*.48;mid[:2]+=rng.normal(0,.085,2);top=p.copy();top[2]+=.48
  rad=rng.uniform(.125,.21);taper([center,center*.85+mid*.15,mid,p,top],[rad*1.15,rad,rad*.86,rad*.68,rad*.52])
  for end in q['branchEndpoints']:
   end=np.asarray(end);start=p.copy();start[2]-=.08;elbow=start*.55+end*.45;elbow[:2]+=rng.normal(0,.095,2);elbow[2]+=rng.uniform(.06,.23);taper([start,elbow,end],[rad*.48,rad*.28,rad*.07],10)
   end2=elbow*.25+end*.75;end2[:2]+=rng.normal(0,.25,2);end2[2]+=.28;taper([elbow,end2],[rad*.19,rad*.04],7)
  count+=1
 if count==0:raise RuntimeError('No safely grounded source-constrained trunks')
 mat=material('2004 inferred regional tree bark',(.075,.048,.030),.88);N,L=mat.node_tree.nodes,mat.node_tree.links;p=N.get('Principled BSDF');tc=N.new('ShaderNodeTexCoord');scl=N.new('ShaderNodeVectorMath');scl.operation='MULTIPLY';scl.inputs[1].default_value=(11,11,1.6);L.new(tc.outputs['Object'],scl.inputs[0]);noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=6;noise.inputs['Detail'].default_value=5;L.new(scl.outputs[0],noise.inputs[0]);r=N.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.028,.022,.017,1);r.color_ramp.elements[1].color=(.16,.115,.080,1);L.new(noise.outputs[0],r.inputs[0]);L.new(r.outputs[0],p.inputs['Base Color']);b=N.new('ShaderNodeBump');b.inputs['Strength'].default_value=.7;b.inputs['Distance'].default_value=.025;L.new(noise.outputs[0],b.inputs['Height']);L.new(b.outputs[0],p.inputs['Normal']);o=mesh('2004 third physically grounded modeled mature tree branches',V,F,mat);bpy.context.view_layer.update()
 return dict(sourceAnchoredCandidates=len(D['trunks']),groundedModeledTrunks=count,limits='Bark/roots/branches modeled near measured low vegetation; actual root position not surveyed.')
