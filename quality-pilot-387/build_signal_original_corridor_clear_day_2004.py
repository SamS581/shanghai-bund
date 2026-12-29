"""Optional physically shaded clear winter day using source sky-color sample
and solar direction. Retain the selected overcast diffuse world for indirect
illumination at reduced strength; use representative clear gradient for
camera/glossy rays and explicit directional sun. Not an HDRI or measured
weather/radiometry. Prior day geometry/materials unaffected except lighting.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(sun_energy=1.65,ambient=.68,variant=1):
 assert .4<sun_energy<4 and .2<ambient<1.1 and variant in (1,2);D=json.load(open(R/'original-corridor-clear-day-lighting-prep-private.json'));assert D['sourceTrainingPhotos']==2 and D['reservePhotos']==1;sun=np.array(D['sunDirectionENU']);assert abs(np.linalg.norm(sun)-1)<1e-4
 s=bpy.context.scene;w=s.world;assert w and w.use_nodes;N,L=w.node_tree.nodes,w.node_tree.links;out=next(n for n in N if n.type=='OUTPUT_WORLD'and n.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
 # A world-position gradient sampled from two real sky photos. Source RGB
 # values converted to approximate scene linear, scaled to account for
 # current view transform. Near-horizon haze is deliberately inferred.
 src=np.asarray(D['sourceSkyEncodedTopMidLow']);lin=np.where(src<=.04045,src/12.92,((src+.055)/1.055)**2.4);lin=np.clip(lin*(1.35 if variant==1 else .83),0,1.);low=lin[2];mid=lin[1];high=lin[0];haze=np.clip(low*.80+np.array([.16,.16,.17]) if variant==1 else low+.035,0,1)
 T=N.new('ShaderNodeTexCoord');sep=N.new('ShaderNodeSeparateXYZ');L.new(T.outputs['Normal'],sep.inputs[0]);r=N.new('ShaderNodeValToRGB');r.color_ramp.interpolation='LINEAR';rr=r.color_ramp;rr.elements[0].position=0.;rr.elements[0].color=(*haze,1.);rr.elements[1].position=1.;rr.elements[1].color=(*high,1.);rr.elements.new(.12).color=(*low,1.);rr.elements.new(.35).color=(*mid,1.);rr.elements.new(.68).color=(*high,1.)
 if variant==2:
  invert=N.new('ShaderNodeMath');invert.operation='MULTIPLY';invert.inputs[1].default_value=-1.;L.new(sep.outputs['Z'],invert.inputs[0]);L.new(invert.outputs[0],r.inputs[0])
 else:L.new(sep.outputs['Z'],r.inputs[0])
 sky=N.new('ShaderNodeBackground');L.new(r.outputs[0],sky.inputs['Color']);sky.inputs['Strength'].default_value=1.
 # Scale prior diffuse world without altering its complex image nodes.
 scale=N.new('ShaderNodeMixShader');scale.inputs[0].default_value=ambient;black=N.new('ShaderNodeBackground');black.inputs['Color'].default_value=(0,0,0,1);black.inputs['Strength'].default_value=0.;L.new(black.outputs[0],scale.inputs[1]);L.new(prior,scale.inputs[2]);lp=N.new('ShaderNodeLightPath');g=N.new('ShaderNodeMath');g.operation='MAXIMUM';L.new(lp.outputs['Is Camera Ray'],g.inputs[0]);L.new(lp.outputs['Is Glossy Ray'],g.inputs[1]);mix=N.new('ShaderNodeMixShader');L.new(g.outputs[0],mix.inputs[0]);L.new(scale.outputs[0],mix.inputs[1]);L.new(sky.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface'])
 # Existing daytime solar lights might be present; turn off only named SUN
 # sources for this alternate day scene, preserve other source fixtures.
 priorSuns=[]
 for o in s.objects:
  if o.type=='LIGHT' and o.data.type=='SUN' and o.data.energy>0:priorSuns.append(o.name);o.data.energy=0.
 ld=bpy.data.lights.new('2004 source-time clear winter sun','SUN');ld.energy=sun_energy;ld.angle=np.deg2rad(.62);ld.color=(1.,.92,.80);o=bpy.data.objects.new(ld.name,ld);bpy.context.collection.objects.link(o);o.rotation_euler=Vector(-sun).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();return dict(sunAzimuthDeg=D['sunAzimuthDeg'],sunElevationDeg=D['sunElevationDeg'],sourceTrainingPhotos=D['sourceTrainingPhotos'],separateReservePhotos=D['reservePhotos'],reservedSkyBandMedianRGBError=D['reservedSkyBandMedianRGBError'],sourceSkySamples=D['trainingSkySamples'],priorSunsDisabled=len(priorSuns),estimatedSunEnergy=sun_energy,ambientScale=ambient,variant=variant,limits='Source-time approximate astronomical sun direction and independently checked sky color. Physically shaded geometry with illustrative irradiance, atmospheric gradient, color transform and directional shadows. Not measured HDR environment or actual calibrated sun intensity.')
