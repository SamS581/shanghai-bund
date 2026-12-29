"""Physical low shrub seating front of third region: source-constrained front alignment,
depth-gated photographic color, inferred panel/cap profile. Source backed front, inferred stone top profile."""
import bpy,numpy as np,json,runpy
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material']
def build(tone=False):
 D=json.load(open(R/'original-corridor-third-shrub-seating-fit-private.json'));P=np.asarray(D['front']);U=np.c_[np.asarray(D['outwardLand']),np.zeros(len(P))];H=np.asarray(D['height']);ss=np.asarray(D['stations']);Z=np.array([0.,0.,1.]);N=len(P)
 mat=material('2004 third low planting seat actual stone',(.19,.19,.18),.8);nt=mat.node_tree;Ns,L=nt.nodes,nt.links;pr=Ns.get('Principled BSDF');uv=Ns.new('ShaderNodeUVMap');uv.uv_map='wall source UV';im=Ns.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(R/'original-corridor-third-shrub-seating-source-atlas-private.jpg'),check_existing=True);im.image.pack();L.new(uv.outputs[0],im.inputs['Vector']);mask=Ns.new('ShaderNodeTexImage');mask.image=bpy.data.images.load(str(R/'original-corridor-third-shrub-seating-source-mask-private.png'),check_existing=True);mask.image.colorspace_settings.name='Non-Color';mask.image.pack();L.new(uv.outputs[0],mask.inputs['Vector'])
 tc=Ns.new('ShaderNodeTexCoord');noise=Ns.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=75;noise.inputs['Detail'].default_value=3;L.new(tc.outputs['Object'],noise.inputs[0]);r=Ns.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.12,.12,.11,1);r.color_ramp.elements[1].color=(.28,.27,.255,1);L.new(noise.outputs[0],r.inputs[0]);mix=Ns.new('ShaderNodeMixRGB');L.new(mask.outputs[0],mix.inputs[0]);L.new(r.outputs[0],mix.inputs[1]);L.new(im.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],pr.inputs['Base Color']);b=Ns.new('ShaderNodeBump');b.inputs['Strength'].default_value=.28;b.inputs['Distance'].default_value=.012;L.new(noise.outputs['Fac'],b.inputs['Height']);L.new(b.outputs[0],pr.inputs['Normal'])
 if tone:
  # Source camera colors were acquired under dusk lighting, not intrinsic
  # granite albedo. Avoid highly visible dark rectangular source-support
  # patches by using a bounded color contribution on consistent stone.
  r.color_ramp.elements[0].color=(.22,.225,.216,1);r.color_ramp.elements[1].color=(.35,.35,.335,1)
  g=Ns.new('ShaderNodeVectorMath');g.operation='SCALE';g.inputs['Scale'].default_value=3.7;L.new(im.outputs[0],g.inputs[0]);L.new(g.outputs[0],mix.inputs[2])
  a=Ns.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=.36;L.new(mask.outputs[0],a.inputs[0]);L.new(a.outputs[0],mix.inputs[0])

 dark=material('2004 third pale granite seat cap',(.34,.34,.32),.65);stone=material('2004 third low planting seat stone',(.28,.28,.27),.85)
 def strip(name,p0,p1,m,withuv=False):
  V=np.stack([p0,p1],axis=1).reshape(-1,3);F=[[2*i,2*i+2,2*i+3,2*i+1] for i in range(N-1)];o=mesh(name,V,F,m)
  if withuv:
   uv=o.data.uv_layers.new(name='wall source UV');a=np.stack([np.c_[(ss-ss[0])/(ss[-1]-ss[0]),np.zeros(N)],np.c_[(ss-ss[0])/(ss[-1]-ss[0]),np.ones(N)]],axis=1).reshape(-1,2).astype(np.float32);uv.data.foreach_set('uv',a[[l.vertex_index for l in o.data.loops]].ravel())
  return o
 strip('2004 third low planting seat source-backed front',P,P+H[:,None]*Z,mat,True)
 strip('2004 third low planting seat rear',P+.48*U,P+.48*U+H[:,None]*Z,stone)
 strip('2004 third low planting seat broad stone top',P-.035*U+H[:,None]*Z,P+.515*U+H[:,None]*Z,dark)
 strip('2004 third low planting seat cap edge',P-.035*U+(H-.065)[:,None]*Z,P-.035*U+H[:,None]*Z,dark)
 strip('2004 third low planting seat plinth',P-.025*U,P-.025*U+Z*.13,stone)
 bpy.context.view_layer.update();return dict(wallLengthM=float(ss[-1]-ss[0]),toneNormalized=bool(tone),independentDepthFitBins=len(D['records']),texture=json.load(open(R/'original-corridor-third-shrub-seating-atlas-metrics-private.json')),limits='Low seating cross section inferred; photo-supported front appearance only; source holdout actual visual comparison required.')
