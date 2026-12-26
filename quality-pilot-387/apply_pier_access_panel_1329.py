"""Source-observed maintenance panel detail for legacy repeated pier style.
Physically shaded neutral granite with source-relative texture, narrow
recessed seam and small metal latch, not a copied opaque photo patch.
Day-only optional candidate; retain selected measured source faces."""
import bpy,json,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320';D=p/'access-panel-1328';A=json.load(open(D/'access-panel-1328-public.json'));P=json.load(open(p/'measure-1320-public.json'))['paletteSRGB'];left,right,top,bottom=A['medianPanelBoundsNormalized'];v0,v1=1-bottom,1-top;lu,lv=A['medianLatchNormalized'];lv=1-lv
def lin(c):
 a=np.asarray(c);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def sc(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if isinstance(x,(int,float)):q.inputs[i].default_value=float(x)
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
# One physical stone shader, using stable original PierUV across front only.
ma=bpy.data.materials.new('1329 physical neutral granite access panel');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');uv=n.new('ShaderNodeUVMap');uv.uv_map='1329 panel uv';s=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs[0],s.inputs[0]);U,V=s.outputs['X'],s.outputs['Y']
def inside(x,a,b):return sc(n,l,'MULTIPLY',sc(n,l,'GREATER_THAN',x,a),sc(n,l,'LESS_THAN',x,b))
def strip(x,a,w):return sc(n,l,'LESS_THAN',sc(n,l,'ABSOLUTE',sc(n,l,'SUBTRACT',x,a)),w)
vert=sc(n,l,'MULTIPLY',sc(n,l,'MAXIMUM',strip(U,left,.0045),strip(U,right,.0045)),inside(V,v0-.004,v1+.004));hor=sc(n,l,'MULTIPLY',sc(n,l,'MAXIMUM',strip(V,v0,.006),strip(V,v1,.006)),inside(U,left-.004,right+.004));seam=sc(n,l,'MAXIMUM',vert,hor)
dx=sc(n,l,'SUBTRACT',U,lu);dy=sc(n,l,'MULTIPLY',sc(n,l,'SUBTRACT',V,lv),.80);rad=sc(n,l,'ADD',sc(n,l,'MULTIPLY',dx,dx),sc(n,l,'MULTIPLY',dy,dy));latch=sc(n,l,'LESS_THAN',rad,.008**2)
tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(D/'pier-relative-detail-1328.png'),check_existing=True);tex.image.colorspace_settings.name='Non-Color';tex.extension='EXTEND';l.new(uv.outputs[0],tex.inputs[0]);scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';scale.inputs['Scale'].default_value=2.;l.new(tex.outputs['Color'],scale.inputs[0])
mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=.70;mul.inputs[1].default_value=tuple(np.clip(lin(P['body'])*2.30,.035,.25))+(1.,);l.new(scale.outputs[0],mul.inputs[2])
shade=sc(n,l,'SUBTRACT',1.,sc(n,l,'MULTIPLY',seam,.36));col=n.new('ShaderNodeMixRGB');col.blend_type='MULTIPLY';col.inputs[0].default_value=1.;l.new(mul.outputs[0],col.inputs[1]);l.new(shade,col.inputs[2]);lock=n.new('ShaderNodeMixRGB');l.new(latch,lock.inputs[0]);l.new(col.outputs[0],lock.inputs[1]);lock.inputs[2].default_value=(.24,.25,.26,1.);l.new(lock.outputs[0],bs.inputs['Base Color']);l.new(sc(n,l,'MULTIPLY',latch,.70),bs.inputs['Metallic']);l.new(sc(n,l,'SUBTRACT',.76,sc(n,l,'MULTIPLY',latch,.44)),bs.inputs['Roughness'])
bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.3;bump.inputs['Distance'].default_value=.015;h=sc(n,l,'ADD',sc(n,l,'SUBTRACT',1.,seam),sc(n,l,'MULTIPLY',latch,.45));l.new(h,bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
rows=[]
for ob in bpy.data.objects:
 if ob.type!='MESH' or not ob.name.startswith('493 lamp anchored inferred pier'):continue
 po=ob.data.polygons[0];old=ob.data.materials[po.material_index]
 if old and old.name.startswith('546 observed pier face'):continue
 oldUV=ob.data.uv_layers.get('PierUV');assert oldUV and len(po.vertices)==4,(ob.name,len(po.vertices))
 ob.data=ob.data.copy();me=ob.data;oldUV=me.uv_layers['PierUV'];new=me.uv_layers.new(name='1329 panel uv')
 for j in me.polygons[0].loop_indices:new.data[j].uv=oldUV.data[j].uv
 idx=len(me.materials);me.materials.append(ma);rows.append((ob,idx))
assert len(rows)>=20,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 if m=='day' and os.getenv('BUND_PIER_PANEL','0')=='1':
  for ob,idx in rows:
   old=ob.data.materials[ob.data.polygons[0].material_index]
   if old and '546 observed pier face' not in old.name:ob.data.polygons[0].material_index=idx
   ob.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
(D/'scene-1329-public.json').write_text(json.dumps({'faces':len(rows),'panelBoundsNormalized':A['medianPanelBoundsNormalized'],'latchNormalized':A['medianLatchNormalized'],'limits':'Repeated inferred same-style pier front faces only; physical material relief and metal latch approximate. Native relative contrast from 3 rectified training images, no pasted source colors. Day-only option, preserve prior selected observed face materials.'},indent=2));print('1329 physically shaded access panel fronts',len(rows),flush=True)
