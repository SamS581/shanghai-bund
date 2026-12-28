"""Actual calibrated direct landward render of wholly withheld panorama
rows 52 and 53, exact perspective cuts independent of prior along-walk views."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];s=bpy.context.scene;cam=s.camera;row=int(sys.argv[-2]);variant=sys.argv[-1];assert row in (52,53);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);M=B@A.T@np.diag([1,-1,-1]);cam.location=Vector(B@C[row]);cam.rotation_euler=Matrix(M).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=18;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=750;s.render.resolution_y=562;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
# Render-only lens bloom trial; no scene geometry/material or exposure edit.
s.use_nodes=True;nt=s.node_tree;nt.nodes.clear()
rl=nt.nodes.new('CompositorNodeRLayers');gl=nt.nodes.new('CompositorNodeGlare')
gl.glare_type='FOG_GLOW';gl.quality='HIGH';gl.threshold=1.5;gl.size=6;gl.mix=1.
mix=nt.nodes.new('CompositorNodeMixRGB');mix.blend_type='ADD';mix.inputs[0].default_value=.35
out=nt.nodes.new('CompositorNodeComposite');nt.links.new(rl.outputs['Image'],gl.inputs['Image']);nt.links.new(rl.outputs['Image'],mix.inputs[1]);nt.links.new(gl.outputs['Image'],mix.inputs[2]);nt.links.new(mix.outputs['Image'],out.inputs['Image'])
s.render.filepath=str(R/f'northern-lawn-landward-reserve{row}-{variant}-render-private.png');bpy.ops.render.render(write_still=True)
