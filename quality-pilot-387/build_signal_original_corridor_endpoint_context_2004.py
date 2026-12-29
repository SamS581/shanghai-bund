"""Non-navigable visual continuation at the exact end of the selected 490m
shore route. Ground fit partly observed, full width/remaining span and
rail/retaining skirt inferred. Existing scene and route remain unchanged."""
import bpy,numpy as np,json,runpy
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
def build(mode="dusk"):
 assert mode in ("day","dusk","night")
 stem="original-corridor-endpoint-context-native-tile-0";atlas=stem+("-atlas-private.jpg" if mode=="dusk" else "-intrinsic-private.jpg");mask=stem+("-mask-private.png" if mode=="dusk" else "-intrinsic-mask-private.png")
 D=json.load(open(R/'original-corridor-endpoint-context-refined-deck-private.json'));T=json.load(open(R/'original-corridor-endpoint-context-native-deck-tile-metrics-private.json'));assert D['seamResidualM']<1e-8 and D['minimumFaceNormalZ']>.85;assert T['tileCount']==1
 helper=runpy.run_path(str(root/'build_signal_original_corridor_remaining_refined_deck_2004.py'));mesh=helper['mesh'];tubes=helper['tubes'];material=helper['material']
 V=np.asarray(D['vertices']);F=[list(reversed(x))for x in D['faces']];old=bpy.data.materials.get('1811 native granite slab material');mat=old.copy() if old else material('endpoint context fallback',(.26,.26,.25),.74);mat.name='2004 endpoint context granite continuation'
 N,L=mat.node_tree.nodes,mat.node_tree.links
 for name in ('Mix (Legacy)','Mix (Legacy).003','Mix (Legacy).004'):
  n=N.get(name)
  if n and n.type=='MIX_RGB':
   for l in list(n.inputs[0].links):L.remove(l)
   n.inputs[0].default_value=0.
 U=N.new('ShaderNodeUVMap');U.uv_map='endpoint context native atlas'
 I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/atlas),check_existing=True);I.image.pack();I.extension='CLIP';L.new(U.outputs[0],I.inputs['Vector'])
 M=N.new('ShaderNodeTexImage');M.image=bpy.data.images.load(str(R/mask),check_existing=True);M.image.colorspace_settings.name='Non-Color';M.image.pack();M.extension='CLIP';L.new(U.outputs[0],M.inputs['Vector'])
 fac=N.new('ShaderNodeMath');fac.operation='MULTIPLY';fac.inputs[1].default_value=.65 if mode=='dusk' else .50;L.new(M.outputs['Color'],fac.inputs[0])
 for p in (n for n in N if n.type=='BSDF_PRINCIPLED'):
  c=p.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');L.new(fac.outputs[0],mix.inputs[0]);L.new(I.outputs['Color'],mix.inputs[2])
  if c.is_linked:L.new(c.links[0].from_socket,mix.inputs[1])
  else:mix.inputs[1].default_value=c.default_value
  L.new(mix.outputs[0],c)
 o=mesh('2004 nonwalkable endpoint context continuation paving',V,F,mat);assert np.median([p.normal.z for p in o.data.polygons])>.85
 for name,co in [('endpoint context native atlas',D['uv']),('1811 slab metric coordinates',D['metricUV']),('continuous physical wall coordinates',D['uv'])]:
  uv=o.data.uv_layers.new(name=name);a=np.asarray(co,np.float32);uv.data.foreach_set('uv',a[[l.vertex_index for l in o.data.loops]].ravel())
 # Inferred visible retaining edge; not a new walkable waterfront.
 stone=material('2004 endpoint context inferred retaining stone',(.29,.28,.25),.78);sv=[];sf=[]
 for e in ('shore','landedge'):
  E=np.asarray(D[e]);start=len(sv)
  for a in E:sv.extend([a.tolist(),[a[0],a[1],-3.45]])
  for i in range(len(E)-1):sf.append([start+2*i,start+2*i+1,start+2*i+3,start+2*i+2])
 mesh('2004 nonwalkable endpoint context retaining skirt',sv,sf,stone)
 rail=np.asarray(D['rail']);shore=np.asarray(D['shore']);u=shore-rail;u[:,2]=0.;u/=np.linalg.norm(u,axis=1,keepdims=True).clip(.001)
 dark=material('2004 endpoint context approximate steel',(.025,.027,.028),.34,.4);thin=material('2004 endpoint context approximate thin rail',(.12,.13,.13),.34,.68)
 thick=[];wires=[];posts=[];curbv=[];curbf=[];Z=np.array([0.,0.,1.])
 for i,(a,b) in enumerate(zip(rail[:-1],rail[1:])):
  ua,ub=u[i:i+2]
  for h,rad in ((.97,.034),(.26,.018)):thick.append((a+ua*(.15*h)+Z*h,b+ub*(.15*h)+Z*h,rad,rad))
  for h in np.arange(.31,.91,.085):wires.append((a+ua*(.15*h)+Z*h,b+ub*(.15*h)+Z*h,.009,.009))
  if i%4==0 and i>0:posts.append((a+Z*.19,a+ua*.15+Z*.97,.025,.028))
  k=len(curbv);aa=a+Z*.11;bb=b+Z*.11;curbv.extend([aa-.17*ua-Z*.11,aa+.17*ua-Z*.11,bb+.17*ub-Z*.11,bb-.17*ub-Z*.11,aa-.17*ua+Z*.11,aa+.17*ua+Z*.11,bb+.17*ub+Z*.11,bb-.17*ub+Z*.11]);curbf.extend([[k+x for x in f]for f in [[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]])
 tubes('2004 nonwalkable endpoint context top rail',thick,dark,12);tubes('2004 nonwalkable endpoint context fine rails',wires,thin,10);tubes('2004 nonwalkable endpoint context posts',posts,dark,12);mesh('2004 nonwalkable endpoint context stone curb',curbv,curbf,stone)
 bpy.context.view_layer.update()
 return dict(seamResidualM=D['seamResidualM'],visibleContextLengthM=D['physicalContextLengthM'],observedAlongExtentM=D['sourceSupportedAlongExtentM'],inferredBeyondM=D['inferredContextBeyondM'],sourceFitPoints=D['qualifiedFitPoints'],sourceGroundViews=D['sourceGroundViews'],supportedAreaM2=T['sourceSupportedAreaM2'],appearanceMode=mode,limits='Endpoint visual extension only, no route extent or navigability claim. Inferred width and approximate railing, actual source texture support mask.')
