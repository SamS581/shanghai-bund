"""Physical stone parapet of third region: source-constrained front alignment,
depth-gated photographic color, inferred panel/cap profile. No hedge across
the visible open plaza."""
import bpy,numpy as np,json,runpy
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material']
def build():
 D=json.load(open(R/'original-corridor-third-wall-fit-private.json'));P=np.asarray(D['front']);U=np.c_[np.asarray(D['outwardLand']),np.zeros(len(P))];H=np.asarray(D['height']);ss=np.asarray(D['stations']);Z=np.array([0.,0.,1.]);N=len(P)
 mat=material('2004 third open plaza actual stone wall',(.19,.19,.18),.8);nt=mat.node_tree;Ns,L=nt.nodes,nt.links;pr=Ns.get('Principled BSDF');uv=Ns.new('ShaderNodeUVMap');uv.uv_map='wall source UV';im=Ns.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(R/'original-corridor-third-wall-source-atlas-private.jpg'),check_existing=True);im.image.pack();L.new(uv.outputs[0],im.inputs['Vector']);mask=Ns.new('ShaderNodeTexImage');mask.image=bpy.data.images.load(str(R/'original-corridor-third-wall-source-mask-private.png'),check_existing=True);mask.image.colorspace_settings.name='Non-Color';mask.image.pack();L.new(uv.outputs[0],mask.inputs['Vector'])
 tc=Ns.new('ShaderNodeTexCoord');noise=Ns.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=75;noise.inputs['Detail'].default_value=3;L.new(tc.outputs['Object'],noise.inputs[0]);r=Ns.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.12,.12,.11,1);r.color_ramp.elements[1].color=(.28,.27,.255,1);L.new(noise.outputs[0],r.inputs[0]);mix=Ns.new('ShaderNodeMixRGB');L.new(mask.outputs[0],mix.inputs[0]);L.new(r.outputs[0],mix.inputs[1]);L.new(im.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],pr.inputs['Base Color']);b=Ns.new('ShaderNodeBump');b.inputs['Strength'].default_value=.28;b.inputs['Distance'].default_value=.012;L.new(noise.outputs['Fac'],b.inputs['Height']);L.new(b.outputs[0],pr.inputs['Normal'])
 dark=material('2004 third dark granite parapet coping',(.052,.055,.055),.55);stone=material('2004 third parapet side stone',(.18,.18,.17),.85)
 def strip(name,p0,p1,m,withuv=False):
  V=np.stack([p0,p1],axis=1).reshape(-1,3);F=[[2*i,2*i+2,2*i+3,2*i+1] for i in range(N-1)];o=mesh(name,V,F,m)
  if withuv:
   uv=o.data.uv_layers.new(name='wall source UV');a=np.stack([np.c_[(ss-ss[0])/(ss[-1]-ss[0]),np.zeros(N)],np.c_[(ss-ss[0])/(ss[-1]-ss[0]),np.ones(N)]],axis=1).reshape(-1,2).astype(np.float32);uv.data.foreach_set('uv',a[[l.vertex_index for l in o.data.loops]].ravel())
  return o
 strip('2004 third open plaza source-backed wall front',P,P+H[:,None]*Z,mat,True)
 strip('2004 third open plaza inferred parapet rear',P+.32*U,P+.32*U+H[:,None]*Z,stone)
 strip('2004 third low parapet dark top',P-.035*U+H[:,None]*Z,P+.355*U+H[:,None]*Z,dark)
 strip('2004 third dark fascia of parapet',P-.035*U+(H-.08)[:,None]*Z,P-.035*U+H[:,None]*Z,dark)
 strip('2004 third granite low plinth',P-.025*U,P-.025*U+Z*.13,stone)
 bpy.context.view_layer.update();return dict(wallLengthM=float(ss[-1]-ss[0]),independentDepthFitBins=len(D['records']),texture=json.load(open(R/'original-corridor-third-wall-atlas-metrics-private.json')),limits='Inferred complete profile, photo-supported front appearance only; source holdout actual visual comparison required.')
