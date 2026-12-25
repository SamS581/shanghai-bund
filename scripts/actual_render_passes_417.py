"""Set compositor outputs for true Cycles auxiliary surface normal and albedo
passes, to preserve geometry/material detail during OIDN. No generated fill."""
import bpy
from pathlib import Path
def add_passes():
 scene=bpy.context.scene
 scene.view_layers[0].cycles.denoising_store_passes=True;scene.use_nodes=True;n=scene.node_tree.nodes;l=scene.node_tree.links;n.clear();rl=n.new('CompositorNodeRLayers');comp=n.new('CompositorNodeComposite');l.new(rl.outputs['Image'],comp.inputs[0]);outs=[]
 for name,key in [('beauty','Image'),('normal','Denoising Normal'),('albedo','Denoising Albedo')]:
  assert key in rl.outputs, list(rl.outputs.keys())
  out=n.new('CompositorNodeOutputFile');out.label=name;out.format.file_format='OPEN_EXR';out.format.color_mode='RGB';out.format.color_depth='32';out.file_slots[0].path=name+'-';l.new(rl.outputs[key],out.inputs[0]);outs.append(out)
 return outs
def pass_path(outs,folder):
 Path(folder).mkdir(parents=True,exist_ok=True)
 for out in outs:out.base_path=str(folder)
