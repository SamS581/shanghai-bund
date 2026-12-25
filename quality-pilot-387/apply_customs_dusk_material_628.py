"""Use training-calibrated true stone color and real source detail instead
of too-dark physical fallback. Leave geometry, daylight, and night unchanged.
Actual reserved-view metrics and visual whole scene required before selection."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'customs-tower-native-614';R=json.load(open(d/'dusk-calibration-628-private.json'))
def linear(a):return [float(x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4) for x in a]
med=np.median(np.array([v['actualDuskStoneMedianSRGB'] for v in R.values()]),axis=0);count=0
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith('617 '):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;key=None
 if ' physical source' in ma.name:
  a=ma.name.split();key=a[1]+'-'+a[2]
  if key not in R:key=None
 if key:
  target=next((x for x in n if x.type=='TEX_IMAGE' and x.image and x.image.name.startswith(key+'.png')),None)
  if target is None:target=next((x for x in n if x.type=='TEX_IMAGE' and x.image and Path(bpy.path.abspath(x.image.filepath)).name==key+'.png'),None)
  if target:
   target.image=bpy.data.images.load(str(d/f'{key}-dusk-calibrated.png'),check_existing=True);target.image.pack()
   # Increase actual training-calibrated radiance within valid UV region.
   for q in n:
    if q.type=='MATH' and q.operation=='MULTIPLY' and not q.inputs[1].is_linked and abs(q.inputs[1].default_value-(.38 if key.startswith('clock') else .20))<1e-4:q.inputs[1].default_value=.90
   count+=1
 else:
  output=n.get('Material Output');prev=output.inputs['Surface'].links[0].from_socket;em=n.new('ShaderNodeEmission');em.inputs[0].default_value=(*linear(med*.96),1);v=n.new('ShaderNodeValue');v.name='628 calibrated dusk stone';v.outputs[0].default_value=0.;m=n.new('ShaderNodeMixShader');l.new(v.outputs[0],m.inputs[0]);l.new(prev,m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],output.inputs['Surface'])
rep={'updatedPhotoFaceMaterials':count,'medianTrainingDuskStoneSRGB':med.tolist(),'limits':'Training source radiance transfer, not calibrated material reflectance; day/night unchanged. Actual candidate evaluation required.'}
(d/'scene-report-628-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-628-customs-calibrated-dusk-candidate.blend'))
