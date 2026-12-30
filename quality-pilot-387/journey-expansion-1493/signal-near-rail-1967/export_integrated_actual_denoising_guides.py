"""Actual Cycles linear guide export patterned on verified CP27 Rome pipeline.
No Blender denoiser assumed. Keep raw EXRs/PFM unchanged; invalid guide fails
closed, no clipping/clamping or synthetic normals/albedo."""
import hashlib,json,numpy as np
from pathlib import Path
PASS_MAP={'raw-linear':'Image','albedo-linear':'Denoising Albedo','normal-linear':'Denoising Normal'}
def configure(scene,out):
 import bpy
 assert not scene.cycles.use_denoising;scene.view_layers[0].cycles.denoising_store_passes=True;prior=dict(useNodes=scene.use_nodes,existingNodes=[n.type for n in scene.node_tree.nodes]if scene.node_tree else[]);scene.use_nodes=True;t=scene.node_tree;t.nodes.clear();raw=t.nodes.new('CompositorNodeRLayers');comp=t.nodes.new('CompositorNodeComposite');t.links.new(raw.outputs['Image'],comp.inputs['Image']);links={}
 for label,source in PASS_MAP.items():
  assert raw.outputs[source].enabled,(label,source);dest=t.nodes.new('CompositorNodeOutputFile');dest.base_path=str(Path(out).resolve());dest.format.file_format='OPEN_EXR';dest.format.color_mode='RGB';dest.format.color_depth='32';dest.format.exr_codec='ZIP';dest.file_slots[0].path=label+'-';t.links.new(raw.outputs[source],dest.inputs[0]);links[label]=source
 return links,prior

def export_pfm(out,links,prior,scene):
 import bpy
 out=Path(out);w=scene.render.resolution_x;h=scene.render.resolution_y;info=dict(guidesActualLinear=True,sourceSockets=links,width=w,height=h,files={},previousCompositor=prior,blenderDenoiserNotRun=True,colorManagement=dict(viewTransform=scene.view_settings.view_transform,look=scene.view_settings.look,exposure=scene.view_settings.exposure,gamma=scene.view_settings.gamma,display=scene.display_settings.display_device),renderImageSettings=dict(format=scene.render.image_settings.file_format,mode=scene.render.image_settings.color_mode,depth=scene.render.image_settings.color_depth));
 for label in PASS_MAP:
  files=sorted(out.glob(label+'-*.exr'));assert len(files)==1,(label,files);p=files[0];im=bpy.data.images.load(str(p.resolve()),check_existing=False);assert tuple(im.size)==(w,h);loaded=im.colorspace_settings.name;im.colorspace_settings.name='Non-Color';rgba=np.empty(w*h*4,dtype=np.float32);im.pixels.foreach_get(rgba);v=np.ascontiguousarray(rgba.reshape(h,w,4)[:,:,:3],dtype='<f4');finite=bool(np.isfinite(v).all());mn=float(np.nanmin(v));mx=float(np.nanmax(v));std=float(np.nanstd(v));normInfo={}
  if label=='raw-linear':valid=finite and mn>=-.01 and mx>.01
  elif label=='albedo-linear':valid=finite and mn>=-.01 and mx<=1.05 and std>.01
  else:
   norm=np.linalg.norm(v,axis=2);normInfo=dict(nonzeroNormFraction=float(np.mean(norm>.5)),maxNorm=float(np.nanmax(norm)),invalidComponentPixels=int(np.any((v<-1.05)|(v>1.05),axis=-1).sum()),invalidNormPixels=int((norm>1.05).sum()));valid=finite and mn>=-1.05 and mx<=1.05 and std>.05 and normInfo['nonzeroNormFraction']>.25 and normInfo['maxNorm']<=1.05
  dst=out/(label+'.pfm');dst.write_bytes(f'PF\n{w} {h}\n-1.0\n'.encode()+v.tobytes());info['files'][label]=dict(exrName=p.name,exrSHA256=hashlib.sha256(p.read_bytes()).hexdigest(),pfmName=dst.name,pfmSHA256=hashlib.sha256(dst.read_bytes()).hexdigest(),pfmBytes=dst.stat().st_size,sourceColorSpace=loaded,actualMin=mn,actualMax=mx,actualStd=std,finite=finite,valid=bool(valid),orientation='Blender bottom-up, little-endian PFM',**normInfo);bpy.data.images.remove(im);print(label,info['files'][label],flush=True)
 info['allGuidesValid']=all(q['valid']for q in info['files'].values());(out/'guide-export-audit-private.json').write_text(json.dumps(info,indent=2));print('guide validation',info['allGuidesValid'],flush=True);return info
