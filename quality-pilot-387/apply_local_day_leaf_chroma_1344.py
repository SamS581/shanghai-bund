"""Local day-only foliage chromaticity from original public training source.
Preserves each existing textured physical leaf's luminance, geometry,
roughness, alpha, normal and reflectance variation. Camera radiance is only
a bounded chromatic proxy, not a measured BRDF. A local smooth coordinate
window keeps all other route materials and dusk/night unchanged."""
import os,json,numpy as np,bpy,re
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-original-foliage-1341'
R=json.load(open(p/'report-1341-public.json'));A=json.load(open(p/'active-leaf-materials-1343-private.json'))
srgb=np.median(np.asarray(R['radiancePaletteRGB'])[1:5],axis=0);lin=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4);chroma=lin/(lin@np.array([.2126,.7152,.0722]));chroma=np.clip(chroma,.20,1.65);chroma/=chroma@np.array([.2126,.7152,.0722])
# Explicit local inventory restricts to physical leaf surfaces. No bark,
# branches, stone, tree trunks, pavement, emissive reconstruction shell.
names=set(m for q in A['localObjectAndCollectionGroups'].values() for m in q['materials'])
def eligible(s):
 s=s.lower()
 return ('leaf' in s or 'leaves' in s or 'foliage' in s) and not any(x in s for x in ('bark','branch','trunk','opacity','core','photo-surface','photo surface','sky','hedge wall'))
switch=[];rows=[]
for m in bpy.data.materials:
 if m.name not in names or not eligible(m.name) or not m.use_nodes:continue
 N=m.node_tree.nodes;L=m.node_tree.links
 # Jacaranda's actual leaf material uses a custom diffuse/translucent
 # node group, not a direct Principled shader. Only intercept its diffuse
 # texture color output, never roughness/alpha/normal maps.
 targets=[]
 for tex in [n for n in N if n.type=='TEX_IMAGE' and n.image and ('leaf' in n.image.name.lower() or 'leaves' in n.image.name.lower())]:
  if 'diff' not in tex.image.name.lower():continue
  sock=tex.outputs.get('Color')
  if sock and sock.is_linked:targets.append((sock,[l.to_socket for l in list(sock.links)],'diffuse-texture'))
 if not targets:
  for bs in [n for n in N if n.type=='BSDF_PRINCIPLED']:
   sock=bs.inputs['Base Color'];old=sock.links[0].from_socket if sock.is_linked else None
   if old is None:
    orig=N.new('ShaderNodeRGB');orig.name='1344 original leaf color';orig.outputs[0].default_value=sock.default_value;old=orig.outputs[0]
   targets.append((old,[sock],'principled-base'))
 for old,socks,kind in targets:
  gray=N.new('ShaderNodeRGBToBW');L.new(old,gray.inputs[0])
  hue=N.new('ShaderNodeMixRGB');hue.blend_type='MULTIPLY';hue.inputs[0].default_value=1.;hue.inputs[2].default_value=(*chroma,1.);L.new(gray.outputs[0],hue.inputs[1])
  geo=N.new('ShaderNodeNewGeometry');sep=N.new('ShaderNodeSeparateXYZ');L.new(geo.outputs['Position'],sep.inputs[0])
  def ramp(a,b,c,d):
   n=N.new('ShaderNodeMapRange');n.interpolation_type='SMOOTHSTEP';n.clamp=True;n.inputs['From Min'].default_value=a;n.inputs['From Max'].default_value=b;n.inputs['To Min'].default_value=c;n.inputs['To Max'].default_value=d;L.new(sep.outputs['Y'],n.inputs['Value']);return n
  lo=ramp(-155.,-140.,0.,1.);hi=ramp(-45.,-30.,1.,0.)
  mask=N.new('ShaderNodeMath');mask.operation='MULTIPLY';L.new(lo.outputs[0],mask.inputs[0]);L.new(hi.outputs[0],mask.inputs[1])
  sw=N.new('ShaderNodeValue');sw.name='1344 local actual day leaf chroma strength';sw.outputs[0].default_value=0.;switch.append(sw)
  fac=N.new('ShaderNodeMath');fac.operation='MULTIPLY';L.new(mask.outputs[0],fac.inputs[0]);L.new(sw.outputs[0],fac.inputs[1])
  mx=N.new('ShaderNodeMixRGB');mx.blend_type='MIX';L.new(fac.outputs[0],mx.inputs[0]);L.new(old,mx.inputs[1]);L.new(hue.outputs[0],mx.inputs[2]);
  for sock in socks:L.new(mx.outputs[0],sock)
  rows.append({'material':m.name,'sourceSocketKind':kind,'affectedColorLinks':len(socks)})
assert rows,'No qualifying physical local leaf materials; do not render no-op candidate'
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(key):
 prev(key)
 for sw in switch:sw.outputs[0].default_value=.65 if key=='day' and os.environ.get('BUND_LOCAL_DAY_FOLIAGE')=='1' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1344-public.json').write_text(json.dumps({'eligiblePhysicalLeafMaterials':rows,'sourceSRGBMedian':srgb.tolist(),'sourceLinearUnitLuminanceChroma':chroma.tolist(),'localZCoreM':[45,140],'featherM':15,'dayMix':.65,'limits':'Bounded source-informed chromatic material adjustment; no new geometry or exact BRDF claim. Preserves original leaf luminance mathematically and original texture alpha, normal, roughness. Other lighting modes switch to zero.'},indent=2))
print('1344 source chroma materials',len(rows),chroma,flush=True)
