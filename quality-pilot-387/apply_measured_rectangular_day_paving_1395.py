"""A local physically shaded granite alternative with source-derived slab
pitch, groove width and observed contrast. Separate fresh material branch
avoids both old blurred photographic seams and stacked generic grid.
World-space grid; bounded support area, feathered edges. Actual source
appearance and walking-eye tests required; exact phase remains uncertain."""
import bpy,json,numpy as np,math,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349/native-joints-1381/rectangle-fit-1382';r=json.load(open(d/'rectangular-joints-1382-public.json'));g=json.load(open(d/'joint-profiles-1383-public.json'));assert all(z['qualifiedPitch'] for z in r['axes']) and g['qualifiedProfile']
matdir=p/'north-context-1016/active-day-1104/original-granite-1336/material-1338';A=json.load(open(matdir/'material-1338-public.json'))['materials'];ims={}
for k,t in A.items():
 im=bpy.data.images.load(str(matdir/t['file']),check_existing=True);im.colorspace_settings.name='Non-Color';ims[k]=im
ma=bpy.data.materials['physically tiled paving tile-08'];n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF');assert b and b.inputs['Base Color'].is_linked
candidates=[]
for q in n:
 if q.type!='MIX_RGB' or not q.inputs[0].is_linked or q.inputs[1].is_linked or q.inputs[2].is_linked:continue
 a=np.array(q.inputs[1].default_value[:3]);bb=np.array(q.inputs[2].default_value[:3]);src=q.inputs[0].links[0].from_node
 if abs(a.mean()-bb.mean())>.045 and src.type=='MATH' and src.operation in ('GREATER_THAN','LESS_THAN','COMPARE','ADD'):candidates.append(q)
assert len(candidates)==1,[(q.name,q.inputs[0].links[0].from_node.name) for q in candidates]
stripe=candidates[0];darkindex=1 if np.mean(stripe.inputs[1].default_value[:3])<np.mean(stripe.inputs[2].default_value[:3]) else 2
original=b.inputs['Base Color'].links[0].from_socket;oldnormal=b.inputs['Normal'].links[0].from_socket if b.inputs['Normal'].is_linked else None
def op(name,a,bb=None):
 q=n.new('ShaderNodeMath');q.name='1385 '+name;q.operation=name
 for j,x in enumerate([a,bb]):
  if x is None:continue
  if isinstance(x,(int,float)):q.inputs[j].default_value=float(x)
  else:l.new(x,q.inputs[j])
 return q.outputs[0]
def smooth(x,lo,hi):
 q=n.new('ShaderNodeMapRange');q.name='1385 local feather';q.interpolation_type='SMOOTHSTEP';q.clamp=True;l.new(x,q.inputs['Value']);q.inputs['From Min'].default_value=lo;q.inputs['From Max'].default_value=hi;return q.outputs['Result']
def mix(f,a,z,name=''):
 q=n.new('ShaderNodeMixRGB');q.name='1385 '+name;l.new(f,q.inputs[0])
 for i,x in enumerate([a,z],1):
  if isinstance(x,tuple):q.inputs[i].default_value=x
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);x=sep.outputs['X'];z=op('MULTIPLY',sep.outputs['Y'],-1.)
th=r['orientationRadians'];U=op('ADD',op('MULTIPLY',x,math.cos(th)),op('MULTIPLY',z,math.sin(th)));V=op('ADD',op('MULTIPLY',x,-math.sin(th)),op('MULTIPLY',z,math.cos(th)))
# Both source-derived joint families plus actual narrow intensity profile.
# Gaussian observed line profile: FWHM is a measured optical upper bound;
# use estimated 1 mm physical bump recess rather than claim measured depth.
joints=[];w=float(g['trainingMedianFWHMM'])
for a,v in zip(r['axes'],[U,V]):
 pitch=float(a['pitchM']);phase=float(a['phase']);f=op('FRACT',op('ADD',op('DIVIDE',v,pitch),.5-phase));dist=op('MULTIPLY',op('ABSOLUTE',op('SUBTRACT',f,.5)),pitch);nr=op('DIVIDE',dist,w/2.35482);joints.append(op('EXPONENT',op('MULTIPLY',op('MULTIPLY',nr,nr),-.5)))
joint=op('MAXIMUM',*joints);dark= stripe.inputs[0].links[0].from_socket
if darkindex==1:dark=op('SUBTRACT',1.,dark)
# Optional whole measured dark slab rows, separately qualified by all
# four camera-level reserves against both previous stripe candidates.
stripeReport=json.load(open(d/'native-stripe-1389-public.json'));assert all(q['physicalSlabRows']['darkF1']>max(q['priorPeriodic']['darkF1'],q['prior2026Nonperiodic']['darkF1']) for q in stripeReport['cameraReserveMetrics'])
rows=[q for q in stripeReport['physicalSlabRows'] if q['selectedDark']];bands=[]
for row in rows:
 a,bb=row['startVM'],row['endVM']
 if bands and abs(a-bands[-1][1])<1e-5:bands[-1][1]=bb
 else:bands.append([a,bb])
newDark=0.
for lo,hi in bands:
 q=op('MULTIPLY',smooth(V,lo-.006,lo+.006),op('SUBTRACT',1.,smooth(V,hi-.006,hi+.006)))
 newDark=op('MAXIMUM',newDark,q)
stripeSwitch=n.new('ShaderNodeValue');stripeSwitch.name='1385 actual slab-row stripe switch';stripeSwitch.outputs[0].default_value=0.
dark=op('ADD',op('MULTIPLY',dark,op('SUBTRACT',1.,stripeSwitch.outputs[0])),op('MULTIPLY',newDark,stripeSwitch.outputs[0]))
pal=n.new('ShaderNodeMixRGB');pal.name='1385 original day stone palette on physical row factors';l.new(dark,pal.inputs[0]);pal.inputs[1].default_value=stripe.inputs[3-darkindex].default_value;pal.inputs[2].default_value=stripe.inputs[darkindex].default_value
tex={}
for k,t in A.items():
 a,bb=t['tileExtentM'];vec=n.new('ShaderNodeCombineXYZ');l.new(op('DIVIDE',U,a),vec.inputs[0]);l.new(op('DIVIDE',V,bb),vec.inputs[1]);tx=n.new('ShaderNodeTexImage');tx.name='1385 source native '+k;tx.image=ims[k];tx.extension='REPEAT';tx.interpolation='Linear';l.new(vec.outputs[0],tx.inputs[0]);v=n.new('ShaderNodeVectorMath');v.operation='SCALE';v.inputs['Scale'].default_value=2;l.new(tx.outputs['Color'],v.inputs[0]);tex[k]=v.outputs[0]
grain=mix(dark,tex['light'],tex['dark'],'native grain palette');mult=n.new('ShaderNodeMixRGB');mult.name='1385 native reflectance';mult.blend_type='MULTIPLY';mult.inputs[0].default_value=.9;l.new(pal.outputs[0],mult.inputs[1]);l.new(grain,mult.inputs[2])
# Approximate sRGB observed joint ratio converted to linear reflectance.
# Ground is physically illuminated, so actual independent image test gates
# any future selection. Bound conservative darkening, do not bake a shadow.
depth=float(np.clip(1-(1-g['trainingRelativeDarkness'])**2.2,.28,.60));jm=n.new('ShaderNodeMixRGB');jm.name='1385 one measured joint family tint';jm.blend_type='MULTIPLY';l.new(joint,jm.inputs[0]);l.new(mult.outputs[0],jm.inputs[1]);jm.inputs[2].default_value=(1-depth,)*3+(1.,)
gate=op('MULTIPLY',smooth(x,9.,12.),op('SUBTRACT',1.,smooth(x,28.,30.5)));gate=op('MULTIPLY',gate,smooth(z,107.8,110.));gate=op('MULTIPLY',gate,op('SUBTRACT',1.,smooth(z,123.,125.8)));sw=n.new('ShaderNodeValue');sw.name='1385 measured grid day switch';sw.outputs[0].default_value=0.;gate=op('MULTIPLY',gate,sw.outputs[0]);l.new(mix(gate,original,jm.outputs[0],'replace old grain and grid locally'),b.inputs['Base Color'])
bw=n.new('ShaderNodeRGBToBW');l.new(grain,bw.inputs[0]);bump=n.new('ShaderNodeBump');bump.name='1385 source native grain shallow estimated relief';bump.inputs['Strength'].default_value=.35;bump.inputs['Distance'].default_value=.001;l.new(bw.outputs[0],bump.inputs['Height']);jb=n.new('ShaderNodeBump');jb.name='1385 measured joint estimated recess';jb.invert=True;jb.inputs['Strength'].default_value=.7;jb.inputs['Distance'].default_value=.0015;l.new(joint,jb.inputs['Height']);l.new(bump.outputs[0],jb.inputs['Normal'])
# Vector interpolation remains exact when gate is zero; avoid color clamp.
if oldnormal is None:oldnormal=geo.outputs['Normal']
A0=n.new('ShaderNodeVectorMath');A0.operation='SCALE';l.new(oldnormal,A0.inputs[0]);l.new(op('SUBTRACT',1.,gate),A0.inputs['Scale']);B0=n.new('ShaderNodeVectorMath');B0.operation='SCALE';l.new(jb.outputs[0],B0.inputs[0]);l.new(gate,B0.inputs['Scale']);N0=n.new('ShaderNodeVectorMath');N0.operation='ADD';l.new(A0.outputs[0],N0.inputs[0]);l.new(B0.outputs[0],N0.inputs[1]);l.new(N0.outputs[0],b.inputs['Normal'])
# A physically calibrated diffuse palette is a separate optional candidate.
# Swatches are trained from source-native actual light/dark median radiance.
# Only enable if the independent colored swatch prediction passes.
calfile=p/'north-context-1016/active-day-1104/original-granite-1336/swatch-1392/albedo-1392-public.json'
cal=json.load(open(calfile)) if calfile.exists() else {};calOK=bool(cal.get('qualifiedIndependentColoredSwatches',False))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);sw.outputs[0].default_value=float(m=='day' and os.getenv('BUND_MEASURED_RECT_PAVING','0')=='1');stripeSwitch.outputs[0].default_value=float(m=='day' and os.getenv('BUND_MEASURED_RECT_STRIPES','0')=='1');pal.inputs[1].default_value=stripe.inputs[3-darkindex].default_value;pal.inputs[2].default_value=stripe.inputs[darkindex].default_value
 if m=='day' and calOK and os.getenv('BUND_MEASURED_RECT_ALBEDO','0')=='1':
  pal.inputs[1].default_value=tuple(cal['candidateColors']['light']['candidateLinearAlbedo'])+(1.,);pal.inputs[2].default_value=tuple(cal['candidateColors']['dark']['candidateLinearAlbedo'])+(1.,)
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'material':ma.name,'stripeMix':stripe.name,'pitchM':[a['pitchM'] for a in r['axes']],'orientationDeg':r['orientationDegreesModulo90'],'opticalFWHMM':w,'candidateTintDepthLinear':depth,'supportFeatherXZ':[9,12,28,30.5,107.8,110,123,125.8],'measuredDarkSlabBandsVM':bands,'calibratedPaletteAvailable':calOK,'geometryAndRoughnessUnchanged':True,'limits':'Measured physical slab dimensions, uncertain absolute phase. Approximate groove depth and relative reflectance. Local alternative, no scene selection until actual appearance and translated comparison.'};(d/'scene-1385-public.json').write_text(json.dumps(rep,indent=2));print('1385 physical rectangular paving',rep,flush=True)
