"""Full-route physical granite trial: independently validated local
native slab directions, pitches, and where possible world phases. One
clean PBR material branch, native stone grain, measured broad band
candidate, optional persistent source-derived low-frequency variation.
No photo-projected seams or new geometry. Stroke phase approximate
where reserved camera phase didn't qualify. Preserve old material outside
observed corridor and when toggled off. Actual render tests required."""
import bpy,json,numpy as np,math,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';root=p/'route-native-joints-1399';F=json.load(open(root/'fit-1401/route-joints-1401-public.json'));B={q['tile']:q for q in json.load(open(root/'stripe-1402/route-stripes-1402-public.json'))['tiles']};A={q['tile']:q for q in json.load(open(root/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);G={q['tile']:q for q in json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']['tiles']};prior={q['tile']:q for q in json.load(open(p/'paving-patterns.json'))['tiles']};assert F['qualifiedPitchFamilies']>=24
matdir=p/'north-context-1016/active-day-1104/original-granite-1336/material-1338';T=json.load(open(matdir/'material-1338-public.json'))['materials'];g=json.load(open(p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349/native-joints-1381/rectangle-fit-1382/joint-profiles-1383-public.json'));assert g['qualifiedProfile'];width=float(g['trainingMedianFWHMM']);depth=float(np.clip(1-(1-g['trainingRelativeDarkness'])**2.2,.28,.60));im={}
for key,t in T.items():
 q=bpy.data.images.load(str(matdir/t['file']),check_existing=True);q.colorspace_settings.name='Non-Color';im[key]=q
widefile=root/'wide-1411/extent-1412/wide-paving-1412-public.json';wide={q['tile']:q for q in json.load(open(widefile))['tiles']} if widefile.exists() else {};relfile=root/'relative-stone-1405/relative-stone-1405-public.json';rel={q['tile']:q for q in json.load(open(relfile))['tiles']} if relfile.exists() else {}
calfile=p/'north-context-1016/active-day-1104/original-granite-1336/swatch-1392/albedo-1392-public.json';cal=json.load(open(calfile)) if calfile.exists() else {};calOK=bool(cal.get('qualifiedIndependentColoredSwatches',False))
# Locate actual original stripe palette without conflating a grout factor.
# Trace constant pitch from upstream math when multiple color mixes exist.
def upstream(node,depth=10,seen=None):
 if seen is None:seen=set()
 if node.name in seen or depth<=0:return []
 seen.add(node.name);out=[node]
 for s in node.inputs:
  for L in s.links:out.extend(upstream(L.from_node,depth-1,seen))
 return out
def find_palette(ma,pr):
 n=ma.node_tree.nodes;rows=[]
 for q in n:
  if q.type!='MIX_RGB' or not q.inputs[0].is_linked or q.inputs[1].is_linked or q.inputs[2].is_linked:continue
  a=np.array(q.inputs[1].default_value[:3]);b=np.array(q.inputs[2].default_value[:3]);src=q.inputs[0].links[0].from_node
  if abs(a.mean()-b.mean())<.006 or src.type!='MATH':continue
  match=False
  for x in upstream(src):
   if x.type=='MATH' and x.operation=='DIVIDE' and not x.inputs[1].is_linked and abs(x.inputs[1].default_value-pr['pitchM'])<.03:match=True
  rows.append((match,abs(a.mean()-b.mean()),q))
 if not rows:return None
 # Genuine period-matching branch preferred. Otherwise require unique
 # constant-color mix; avoid guessing which unrelated shader is stripe.
 matches=[z for z in rows if z[0]]
 if len(matches)==1:return matches[0][2]
 if len(rows)==1:return rows[0][2]
 strong=[z for z in rows if z[1]>.045]
 if len(strong)==1:return strong[0][2]
 return None
ma8=bpy.data.materials['physically tiled paving tile-08'];base8=find_palette(ma8,prior['tile-08']);assert base8 is not None
def colors(q):
 a=tuple(q.inputs[1].default_value);b=tuple(q.inputs[2].default_value)
 return (a,b,1) if np.mean(a[:3])<np.mean(b[:3]) else (b,a,2)
fallbackD,fallbackL,_=colors(base8);medianPitch={axis:float(np.median([a['pitchM'] for t in F['tiles'] for a in t['axes'] if a['axis']==axis and a.get('qualifiedPitch')])) for axis in (0,1)};states=[];rows=[]
for t in F['tiles']:
 tile=t['tile'];pr=prior[tile];broad=B.get(tile);anchor=A.get(tile);ma=bpy.data.materials.get('physically tiled paving '+tile)
 if not ma or not ma.use_nodes or not t['qualifiedOrientation']:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF')
 if not b or not b.inputs['Base Color'].is_linked:continue
 old=b.inputs['Base Color'].links[0].from_socket;oldnormal=b.inputs['Normal'].links[0].from_socket if b.inputs['Normal'].is_linked else None;stripe=find_palette(ma,pr)
 if stripe:darkC,lightC,darkIndex=colors(stripe)
 else:
  # Explicitly inferred fallback palette from actual existing tile08
  # shader, bounded relative change from previously observed material.
  # Do not mistake old grayscale captured radiance for absolute albedo.
  ratio=float(np.clip(pr['lightRGBGray']/max(prior['tile-08']['lightRGBGray'],.05),.88,1.12));darkC=tuple(np.clip(np.array(fallbackD[:3])*ratio,0,1))+(1.,);lightC=tuple(np.clip(np.array(fallbackL[:3])*ratio,0,1))+(1.,);darkIndex=2
 def op(name,a,bb=None):
  q=n.new('ShaderNodeMath');q.name='1407 '+name;q.operation=name
  for j,x in enumerate([a,bb]):
   if x is None:continue
   if isinstance(x,(int,float,np.number)):q.inputs[j].default_value=float(x)
   else:l.new(x,q.inputs[j])
  return q.outputs[0]
 def ramp(x,lo,hi):
  q=n.new('ShaderNodeMapRange');q.name='1407 smooth corridor or band support';q.interpolation_type='SMOOTHSTEP';q.clamp=True;l.new(x,q.inputs['Value']);q.inputs['From Min'].default_value=float(lo);q.inputs['From Max'].default_value=float(hi);return q.outputs['Result']
 def mix(f,a,c,name=''):
  q=n.new('ShaderNodeMixRGB');q.name='1407 '+name;l.new(f,q.inputs[0])
  for i,x in enumerate([a,c],1):
   if isinstance(x,tuple):q.inputs[i].default_value=x
   else:l.new(x,q.inputs[i])
  return q.outputs[0]
 geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);X=sep.outputs['X'];Z=op('MULTIPLY',sep.outputs['Y'],-1.);th=t['orientationRadians'];U=op('ADD',op('MULTIPLY',X,math.cos(th)),op('MULTIPLY',Z,math.sin(th)));V=op('ADD',op('MULTIPLY',X,-math.sin(th)),op('MULTIPLY',Z,math.cos(th)))
 # Measured local slab directions/pitches. One unresolved short pitch
 # (crowded tile03) inherits neighboring/route median as explicit inference.
 axes=[];joints=[]
 for i,C in enumerate([U,V]):
  a=next((q for q in t['axes'] if q['axis']==i),{})
  pitch=float(a.get('pitchM',medianPitch[i]) if a.get('qualifiedPitch') else medianPitch[i]);phase=float(a.get('phase',.0));exact=bool(a.get('qualifiedWorldGrid'))
  if i==1 and anchor:
   phase=float(anchor['selectedPhase']);exact=bool(anchor['selectedFixedPhaseQualified'])
  f=op('FRACT',op('ADD',op('DIVIDE',C,pitch),.5-phase));dist=op('MULTIPLY',op('ABSOLUTE',op('SUBTRACT',f,.5)),pitch);r=op('DIVIDE',dist,width/2.35482);joints.append(op('EXPONENT',op('MULTIPLY',op('MULTIPLY',r,r),-.5)));axes.append({'axis':i,'pitchM':pitch,'phase':phase,'pitchMeasured':bool(a.get('qualifiedPitch')),'phaseQualified':exact})
 joint=op('MAXIMUM',*joints)
 if stripe:
  dark=stripe.inputs[0].links[0].from_socket
  if darkIndex==1:dark=op('SUBTRACT',1.,dark)
 else:
  q0=op('SUBTRACT',Z,op('MULTIPLY',X,pr['slopeDzDx']));f=op('FRACT',op('ADD',op('DIVIDE',q0,pr['pitchM']),.5-pr['phaseCenter']));dark=op('LESS_THAN',op('ABSOLUTE',op('SUBTRACT',f,.5)),pr['bandWidthFraction']*.5)
 # Real broad bands only where independent camera reserve passed.
 sb=n.new('ShaderNodeValue');sb.name='1407 measured band switch';sb.outputs[0].default_value=0.;bands=[]
 if broad and broad['qualifiedBandCandidate']:
  if anchor:bands=[(q['candidateStartVM'],q['candidateEndVM']) for q in anchor['bands']]
  else:bands=[(q['centerVM']-q['widthM']/2,q['centerVM']+q['widthM']/2) for q in broad['bands']]
  new=0.
  for lo0,hi0 in bands:new=op('MAXIMUM',new,op('MULTIPLY',ramp(V,lo0-.018,lo0+.018),op('SUBTRACT',1.,ramp(V,hi0-.018,hi0+.018))))
  mn=min(q[0] for q in bands);mx=max(q[1] for q in bands);support=op('MULTIPLY',ramp(V,mn-2.2,mn-1.6),op('SUBTRACT',1.,ramp(V,mx+1.6,mx+2.2)));swb=op('MULTIPLY',support,sb.outputs[0]);dark=op('ADD',op('MULTIPLY',dark,op('SUBTRACT',1.,swb)),op('MULTIPLY',new,swb))
 pal=n.new('ShaderNodeMixRGB');pal.name='1407 physical light dark palette';l.new(dark,pal.inputs[0]);pal.inputs[1].default_value=lightC;pal.inputs[2].default_value=darkC
 tex={}
 for k,cfg in T.items():
  a,c=cfg['tileExtentM'];vec=n.new('ShaderNodeCombineXYZ');l.new(op('DIVIDE',U,a),vec.inputs[0]);l.new(op('DIVIDE',V,c),vec.inputs[1]);q=n.new('ShaderNodeTexImage');q.name='1407 source-native '+k+' granite interiors';q.image=im[k];q.extension='REPEAT';q.interpolation='Linear';l.new(vec.outputs[0],q.inputs[0]);sc=n.new('ShaderNodeVectorMath');sc.operation='SCALE';sc.inputs['Scale'].default_value=2.;l.new(q.outputs['Color'],sc.inputs[0]);tex[k]=sc.outputs[0]
 grain=mix(dark,tex['light'],tex['dark'],'single source grain');mult=n.new('ShaderNodeMixRGB');mult.blend_type='MULTIPLY';mult.name='1407 single reflectance grain';mult.inputs[0].default_value=.9;l.new(pal.outputs[0],mult.inputs[1]);l.new(grain,mult.inputs[2]);color=mult.outputs[0];rv=n.new('ShaderNodeValue');rv.name='1407 persistent coarse detail switch';rv.outputs[0].default_value=0.;relOK=rel.get(tile,{}).get('qualifiedRelativeVariation',False)
 if relOK:
  spec=rel[tile];x0,z0,x1,z1=spec['boundsXZ'];q=n.new('ShaderNodeTexImage');q.name='1407 actual persistent relative stone detail';q.image=bpy.data.images.load(str(root/'relative-stone-1405'/(tile+'-relative-private.png')),check_existing=True);q.image.colorspace_settings.name='Non-Color';q.extension='CLIP';q.interpolation='Linear';uv=n.new('ShaderNodeCombineXYZ');l.new(op('DIVIDE',op('SUBTRACT',X,x0),x1-x0),uv.inputs[0]);l.new(op('SUBTRACT',1.,op('DIVIDE',op('SUBTRACT',Z,z0),z1-z0)),uv.inputs[1]);l.new(uv.outputs[0],q.inputs[0]);sc=n.new('ShaderNodeVectorMath');sc.operation='SCALE';sc.inputs['Scale'].default_value=2.;l.new(q.outputs['Color'],sc.inputs[0]);mt=n.new('ShaderNodeMixRGB');mt.blend_type='MULTIPLY';mt.name='1407 corroborated coarse reflectance detail';l.new(op('MULTIPLY',q.outputs['Alpha'],rv.outputs[0]),mt.inputs[0]);l.new(color,mt.inputs[1]);l.new(sc.outputs[0],mt.inputs[2]);color=mt.outputs[0]
 jm=n.new('ShaderNodeMixRGB');jm.name='1407 measured narrow groove only';jm.blend_type='MULTIPLY';l.new(joint,jm.inputs[0]);l.new(color,jm.inputs[1]);jm.inputs[2].default_value=(1-depth,)*3+(1.,)
 # Apply to physically observed walk corridor only. Per-tile smooth
 # centerline approximation is a material support gate, not navigation.
 z0,z1=G[tile]['boundsXZ'][1::2];zs=np.linspace(z0,z1,40);xs=np.interp(zs,E[:,0],E[:,1]);zm=(z0+z1)/2;coef=np.polynomial.polynomial.polyfit((zs-zm)/20,xs,2);q=op('DIVIDE',op('SUBTRACT',Z,zm),20.);center=op('ADD',float(coef[0]),op('MULTIPLY',q,op('ADD',float(coef[1]),op('MULTIPLY',q,float(coef[2])))));offset=op('ABSOLUTE',op('SUBTRACT',X,center));gate=op('SUBTRACT',1.,ramp(offset,3.7,5.0));wideOK=bool(wide.get(tile,{}).get('wideMaterialGatePrepared'));ws=n.new('ShaderNodeValue');ws.name='1414 wider corroborated material extent';ws.outputs[0].default_value=0.
 if wideOK:
  ext=wide[tile]['extent'];x0,z0,x1,z1=ext['boundsXZ'];q=n.new('ShaderNodeTexImage');q.name='1414 measured wider pavement visual extent';q.image=bpy.data.images.load(str(root/'wide-1411/extent-1412'/ext['file']),check_existing=True);q.image.colorspace_settings.name='Non-Color';q.extension='CLIP';q.interpolation='Linear';uv=n.new('ShaderNodeCombineXYZ');l.new(op('DIVIDE',op('SUBTRACT',X,x0),x1-x0),uv.inputs[0]);l.new(op('SUBTRACT',1.,op('DIVIDE',op('SUBTRACT',Z,z0),z1-z0)),uv.inputs[1]);l.new(uv.outputs[0],q.inputs[0]);bw0=n.new('ShaderNodeRGBToBW');l.new(q.outputs['Color'],bw0.inputs[0]);gate=op('MAXIMUM',gate,op('MULTIPLY',bw0.outputs[0],ws.outputs[0]))
 sw=n.new('ShaderNodeValue');sw.name='1407 route measured material switch';sw.outputs[0].default_value=0.;gate=op('MULTIPLY',gate,sw.outputs[0]);l.new(mix(gate,old,jm.outputs[0],'replace duplicated seams in corridor'),b.inputs['Base Color'])
 bw=n.new('ShaderNodeRGBToBW');l.new(grain,bw.inputs[0]);bump=n.new('ShaderNodeBump');bump.name='1407 actual source fine grain physical relief';bump.inputs['Strength'].default_value=.35;bump.inputs['Distance'].default_value=.001;l.new(bw.outputs[0],bump.inputs['Height']);jb=n.new('ShaderNodeBump');jb.name='1407 approximate 1.5mm groove recess';jb.invert=True;jb.inputs['Strength'].default_value=.7;jb.inputs['Distance'].default_value=.0015;l.new(joint,jb.inputs['Height']);l.new(bump.outputs[0],jb.inputs['Normal']);oldnormal=geo.outputs['Normal'] if oldnormal is None else oldnormal;a0=n.new('ShaderNodeVectorMath');a0.operation='SCALE';l.new(oldnormal,a0.inputs[0]);l.new(op('SUBTRACT',1.,gate),a0.inputs['Scale']);b0=n.new('ShaderNodeVectorMath');b0.operation='SCALE';l.new(jb.outputs[0],b0.inputs[0]);l.new(gate,b0.inputs['Scale']);q=n.new('ShaderNodeVectorMath');q.operation='ADD';l.new(a0.outputs[0],q.inputs[0]);l.new(b0.outputs[0],q.inputs[1]);l.new(q.outputs[0],b.inputs['Normal'])
 states.append((sw,sb,rv,pal,stripe,darkIndex,lightC,darkC,relOK,ws,wideOK));rows.append({'tile':tile,'orientationDeg':t['orientationDegModulo90'],'axes':axes,'originalPaletteRecovered':stripe is not None,'qualifiedStripeBands':len(bands),'persistentVariationAvailable':bool(relOK),'widerSourceGeometryAvailable':wideOK,'estimatedSupportGateHalfWidthM':[3.7,5.0]})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);variant=os.getenv('BUND_ROUTE_PAVING_VARIANT','off');modes=os.getenv('BUND_ROUTE_PAVING_MODES','day,dusk,night').split(',');on=m in modes and variant!='off'
 for sw,sb,rv,pal,stripe,darkIndex,lightC,darkC,relOK,ws,wideOK in states:
  sw.outputs[0].default_value=float(on);ws.outputs[0].default_value=float(on and wideOK and os.getenv('BUND_ROUTE_WIDE_MATERIAL','0')=='1');sb.outputs[0].default_value=float(on and variant in ('bands','variation','calibrated'));rv.outputs[0].default_value=float(on and relOK and variant in ('variation','calibrated'))
  if stripe:
   pal.inputs[1].default_value=stripe.inputs[3-darkIndex].default_value;pal.inputs[2].default_value=stripe.inputs[darkIndex].default_value
  else:pal.inputs[1].default_value=lightC;pal.inputs[2].default_value=darkC
  if on and variant=='calibrated' and calOK:
   pal.inputs[1].default_value=tuple(cal['candidateColors']['light']['candidateLinearAlbedo'])+(1.,);pal.inputs[2].default_value=tuple(cal['candidateColors']['dark']['candidateLinearAlbedo'])+(1.,)
bpy.app.driver_namespace['apply_selected_923']=mode
assert len(rows)>=12,len(rows)
rep={'tiles':rows,'qualifiedIndependentSourcePitchFamilies':F['qualifiedPitchFamilies'],'qualifiedIndependentSourceFixedPhaseFamilies':F['qualifiedFixedWorldFamilies'],'sourceProfileOpticalWidthM':width,'relativeVariationQualifiedTiles':sum(q['persistentVariationAvailable'] for q in rows),'calibratedPaletteAvailable':calOK,'widerGroundCandidateTiles':sum(q['widerSourceGeometryAvailable'] for q in rows),'limits':'All-route physical candidate, source-measured tile dimensions and stripe bands. Approximate phase where independent camera check failed; one crowded short pitch inferred. Original palettes preserved where recovered, bounded fallback otherwise. Actual appearance and walking validation required; no selected scene changes.'};(root/'scene-1414-public.json').write_text(json.dumps(rep,indent=2));print('1414 actual physical route material graph',[(q['tile'],q['originalPaletteRecovered'],q['qualifiedStripeBands'],q['persistentVariationAvailable']) for q in rows],flush=True)
