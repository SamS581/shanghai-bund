"""Alternate representative night haze plus bounded earlier-promenade inferred
urban spill. Source sky color measured in two authorized photos; foreground
lighting estimated and must be compared in actual walking views. Northern
selected lighting unchanged, no absolute irradiance/fixture survey claim.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-night-representative-sky-color-private.json'));src=np.asarray(D['medianEncodedTopMidLow']);lin=np.where(src<=.04045,src/12.92,((src+.055)/1.055)**2.4);s=bpy.context.scene;w=s.world.copy();s.world=w;w.use_nodes=True;N,L=w.node_tree.nodes,w.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_WORLD'and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket;T=N.new('ShaderNodeTexCoord');V=N.new('ShaderNodeVectorMath');V.operation='SCALE';V.inputs['Scale'].default_value=-1.;L.new(T.outputs['Normal'],V.inputs[0]);S=N.new('ShaderNodeSeparateXYZ');L.new(V.outputs[0],S.inputs[0]);r=N.new('ShaderNodeValToRGB');rr=r.color_ramp;rr.elements[0].position=0.;rr.elements[0].color=(*lin[2],1.);rr.elements[1].position=1.;rr.elements[1].color=(*lin[0],1.);rr.elements.new(.35).color=(*lin[1],1.);rr.elements.new(.72).color=(*lin[0],1.);L.new(S.outputs['Z'],r.inputs[0]);bg=N.new('ShaderNodeBackground');L.new(r.outputs[0],bg.inputs['Color']);bg.inputs['Strength'].default_value=1.;lp=N.new('ShaderNodeLightPath');f=N.new('ShaderNodeMath');f.operation='MAXIMUM';L.new(lp.outputs['Is Camera Ray'],f.inputs[0]);L.new(lp.outputs['Is Glossy Ray'],f.inputs[1]);M=N.new('ShaderNodeMixShader');L.new(f.outputs[0],M.inputs[0]);L.new(prior,M.inputs[1]);L.new(bg.outputs[0],M.inputs[2]);L.new(M.outputs[0],out.inputs['Surface'])
 G=[json.load(open(R/('original-corridor-refined-deck-private.json' if reg=='first' else 'original-corridor-next-refined-deck-private.json' if reg=='second' else f'original-corridor-{reg}-refined-deck-private.json')))for reg in ('first','second','third','fourth','fifth')];V=np.concatenate([np.asarray(g['vertices']).reshape(-1,31,3)if i==0 else np.asarray(g['vertices']).reshape(-1,31,3)[1:]for i,g in enumerate(G)]);ss=np.concatenate([np.linspace(g['stationStart'],g['stationEnd'],len(g['vertices'])//31) if i==0 else np.linspace(g['stationStart'],g['stationEnd'],len(g['vertices'])//31)[1:] for i,g in enumerate(G)]);lights=[];count=0
 # Earlier lamp brightness trial only; keep previously validated sixth local
 # gain separate, so existing northern lighting is unchanged.
 for o in s.objects:
  if o.type!='LIGHT' or 'tracked dusk lantern' not in o.data.name.lower() or not o.data.name.startswith('2004 '):continue
  dist=np.linalg.norm(V[:,15,:2]-np.asarray(o.matrix_world.translation)[:2],axis=1);i=int(dist.argmin())
  if dist[i]>13 or ss[i]>ss[-1]-8:continue
  before=o.data.energy;o.data.energy=min(210.,max(before,before*3.5));lights.append((before,float(o.data.energy)))
 for st in np.arange(ss[0]+10,ss[-1]-8,27.):
  i=int(np.argmin(abs(ss-st)));c=V[i,15].copy();land=V[i,-1].copy();side=land-c;side[2]=0.;side/=np.linalg.norm(side);loc=land+side*2.7+np.array([0,0,5.8]);target=c+np.array([0,0,.2]);ld=bpy.data.lights.new('2004 inferred earlier urban spill area','AREA');ld.energy=380.;ld.color=(1.,.80,.61);ld.shape='RECTANGLE';ld.size=14.;ld.size_y=8.;ob=bpy.data.objects.new(ld.name,ld);bpy.context.collection.objects.link(ob);ob.location=Vector(loc);ob.rotation_euler=Vector(target-loc).to_track_quat('-Z','Y').to_euler();count+=1
 bpy.context.view_layer.update();return dict(skyTrainingPhotos=D['trainingPhotos'],skyReservePhotos=D['reservePhotos'],skyTrainingSamples=D['trainingSamples'],reserveSkyBandMedianRGBError=D['reserveBandMedianRGBError'],earlierLanternsAdjusted=len(lights),earlierInferredSpillAreas=count,illustrativeSpillEnergy=380.,limits='Source-supported representative night urban sky hue and inferred earlier path illumination only. Prior northern lamp setup retained. No calibrated brightness, site fixture count or exact light output. Actual separate walking views required before selection.')
