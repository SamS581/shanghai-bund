"""Reinstall the selected 923 mode hook on a precomposed .blend scene.
The selected geometry is immutable; no new geometry, source data or
candidate is selected here. Independent pixel equivalence required."""
from pathlib import Path
import os,bpy,json,numpy as np
p=Path.cwd()/'quality-pilot-387'
scene=bpy.context.scene
red_names=json.loads(scene['959 red legacy visibility JSON'])
opts=json.loads(scene['959 options JSON'])
for k in ('BUND_HSBC_SIDE_906','BUND_TELEGRAPH_894','BUND_CONTEXT_TOWERS_921','BUND_CUSTOMS_NIGHT_912','BUND_HSBC_CORNER_927','BUND_JIUSHI_933','BUND_RED_OTHER_MODES','BUND_TELEGRAPH_OTHER_MODES','BUND_JIUSHI_OTHER_MODES','BUND_WIP_ROUTE_TRAFFIC','BUND_WIP_NORTH_TERRACE'):
 os.environ.pop(k,None)
os.environ.update(opts)
telegraph=os.environ.get('BUND_TELEGRAPH_894')=='1'
if telegraph:
 old_894=json.load(open(p/'telegraph-front-889/old-894-hide-private.json'))
 generic_894=bpy.data.objects['solid building 178408810']
 coords_894={key:np.array(generic_894[f'894 {key}Coordinates'],dtype='f4') for key in ['old','new']}
def apply_selected_923(mode):
 assert mode in ('day','dusk','night')
 red=mode=='dusk' or os.environ.get('BUND_RED_OTHER_MODES')=='1'
 tele=telegraph and (mode=='dusk' or os.environ.get('BUND_TELEGRAPH_OTHER_MODES')=='1')
 jiushi=mode=='dusk' or os.environ.get('BUND_JIUSHI_OTHER_MODES')=='1'
 if telegraph:
  for name,hidden in old_894.items():bpy.data.objects[name].hide_render=True if tele else hidden
  generic_894.data.vertices.foreach_set('co',coords_894['new' if tele else 'old']);generic_894.data.update();generic_894.hide_render=False
  for o in bpy.data.objects:
   if o.name.startswith('894 '):o.hide_render=not tele
 for name,hidden in red_names.items():bpy.data.objects[name].hide_render=True if red else hidden
 bpy.data.objects['solid building ovt-84cb5149-611f-4985-b284-d4579d593c69'].hide_render=True
 for o in bpy.data.objects:
  if o.name.startswith(('873 ','887 ')):o.hide_render=False
  if o.name.startswith(('868 ','899 ')):o.hide_render=not red
  if o.get('921 candidate'):o.hide_render=False
  if o.get('906 candidate'):o.hide_render=mode!='dusk'
  if o.get('933 candidate'):o.hide_render=not jiushi
 if os.environ.get('BUND_CONTEXT_TOWERS_921')=='1':bpy.data.objects['solid building 378107180'].hide_render=True
 for ma in bpy.data.materials:
  if not ma.use_nodes:continue
  for node in ma.node_tree.nodes:
   if node.type=='VALUE':
    if node.name.startswith('894 observed '):node.outputs[0].default_value=float(tele and node.name.endswith(' '+mode))*node.get('modeWeight',.8)
    elif node.name=='894 physical night intensity':node.outputs[0].default_value=node.get('nightWeight',0.) if tele and mode=='night' else 0.
    elif node.name=='840 native day fixed facade':node.outputs[0].default_value=float(mode=='day')
    elif node.name=='885 physical native dusk body':node.outputs[0].default_value=float(mode=='dusk')
    elif node.name=='899 native captured dusk':node.outputs[0].default_value=float(mode=='dusk')
    elif node.name=='921 fixed native dusk':node.outputs[0].default_value=.86 if mode=='dusk' else 0.
    elif node.name=='921 inferred night window':node.outputs[0].default_value=float(node.get('nightWeight',0.)) if mode=='night' else 0.
    elif node.name=='912 physical night archive detail':node.outputs[0].default_value=float(node.get('weight',.8)) if mode=='night' else 0.
    elif node.name=='906 native dusk side':node.outputs[0].default_value=.75 if mode=='dusk' else 0.
    elif node.name=='927 corner native dusk':node.outputs[0].default_value=.94 if mode=='dusk' else 0.
    elif node.name=='933 fixed native dusk':node.outputs[0].default_value=.78 if mode=='dusk' else 0.
    elif node.name=='933 physical inferred night':node.outputs[0].default_value=float(node.get('weight',0.)) if jiushi and mode=='night' else 0.
   if node.type=='BSDF_PRINCIPLED' and ma.name.startswith('873 '):
    # Historical night photos show the lit gold crown. Physical lighting
    # is an approximate state; no claim of 2025 measured absolute radiance.
    if 'crown stainless ribs' in ma.name:node.inputs['Emission Strength'].default_value=1.25 if mode=='night' else 0.
    elif 'crown pale metallic bands' in ma.name:node.inputs['Emission Strength'].default_value=.42 if mode=='night' else 0.
    elif 'occupied window' in ma.name:node.inputs['Emission Strength'].default_value=.32 if mode=='night' else .20 if mode=='dusk' else 0.
   if node.type=='BSDF_PRINCIPLED' and ma.name.startswith('899 native warm window'):
    if 'originalEmission923' not in ma:ma['originalEmission923']=float(node.inputs['Emission Strength'].default_value)
    node.inputs['Emission Strength'].default_value=float(ma['originalEmission923']) if red and mode!='day' else 0.
 print('923 selected mode',mode,flush=True)
# Store mode callback in Blender driver namespace because separate -P
# scripts have separate globals; do not persist new .blend in tight disk.
bpy.app.driver_namespace['apply_selected_923']=apply_selected_923
# Runtime recovery inventory: preserve only actual external images in addition
# to explicit mode-switch assets. Does not change the scene.
root=Path.cwd();external=[]
for im in bpy.data.images:
 if im.source not in ('FILE','TILED','MOVIE','SEQUENCE') or not im.filepath:continue
 path=Path(bpy.path.abspath(im.filepath))
 try:rel=str(path.relative_to(root))
 except ValueError:rel=str(path)
 external.append({'name':im.name,'path':rel,'packed':bool(im.packed_file),'exists':path.is_file()})
(p/'composed-959-image-inventory-private.json').write_text(json.dumps(external,indent=2))
water=bpy.data.materials.get('rough Huangpu water')
if water:
 def socket_value(s):
  v=getattr(s,'default_value',None)
  if isinstance(v,(int,float,str,bool)):return v
  try:return list(v)
  except TypeError:return None
 report=[{'name':n.name,'type':n.type,'inputs':{s.name:socket_value(s) for s in n.inputs if not s.is_linked}} for n in water.node_tree.nodes]
 (p/'water-material-959-private.json').write_text(json.dumps({'nodes':report,'links':[{'from':l.from_node.name,'output':l.from_socket.name,'to':l.to_node.name,'input':l.to_socket.name} for l in water.node_tree.links]},indent=2))
# Ground shader audit for the current selected scene. Inspect actual linked
# color sources and roughness, not hypothetical pavement appearance.
ground=[]
for ob in bpy.data.objects:
 if ob.type!='MESH' or not ob.name.startswith(('photographic paving band','physical pavement','photo-derived paving')):continue
 for ma in ob.data.materials:
  if not ma or not ma.use_nodes:continue
  n=ma.node_tree.nodes;bs=next((q for q in n if q.type=='BSDF_PRINCIPLED'),None)
  ground.append({'object':ob.name,'material':ma.name,'images':[{'name':q.name,'path':q.image.filepath if q.image else None,'width':int(q.image.size[0]) if q.image else None,'height':int(q.image.size[1]) if q.image else None} for q in n if q.type=='TEX_IMAGE'],'nodes':[{'name':q.name,'type':q.type} for q in n],'baseColorInput':(bs.inputs['Base Color'].links[0].from_node.name if bs and bs.inputs['Base Color'].is_linked else None),'links':[{'from':l.from_node.name,'output':l.from_socket.name,'to':l.to_node.name,'input':l.to_socket.name} for l in ma.node_tree.links]})
(p/'pavement-material-959-private.json').write_text(json.dumps(ground,indent=2))
