"""Position-based interpolation of calibrated dusk sky anchors in Blender.
Use linear-radiance MixRGB, not pixel/geometry transition. Explicit call
after mode_setup and camera placement. Day/night return to primary sky.
This supports a future runtime per-position uniform.
"""
import bpy,json,numpy as np
from pathlib import Path
skyRoot=Path.cwd()/'quality-pilot-387/route-sky-766';skyAnchors=json.load(open(skyRoot/'manifest-private.json'))['anchors'];skyZ=np.array([q['stationM'] for q in skyAnchors])
def install_route_sky_766():
 s=bpy.context.scene;nodes=s.world.node_tree.nodes;L=s.world.node_tree.links
 primary=next(n for n in nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky')
 existing=nodes.get('766 linear route sky blend')
 if existing:
  return primary,nodes['766 secondary route sky'],existing
 secondary=nodes.new('ShaderNodeTexEnvironment');secondary.name='766 secondary route sky';secondary.projection=primary.projection;secondary.interpolation=primary.interpolation
 if primary.inputs['Vector'].is_linked:L.new(primary.inputs['Vector'].links[0].from_socket,secondary.inputs['Vector'])
 else:secondary.inputs['Vector'].default_value=primary.inputs['Vector'].default_value
 destinations=[l.to_socket for l in list(primary.outputs['Color'].links)]
 blend=nodes.new('ShaderNodeMixRGB');blend.name='766 linear route sky blend';blend.blend_type='MIX';blend.inputs[0].default_value=0.
 for dest in destinations:L.new(blend.outputs['Color'],dest)
 L.new(primary.outputs['Color'],blend.inputs[1]);L.new(secondary.outputs['Color'],blend.inputs[2])
 return primary,secondary,blend
def set_route_sky_766(station,mode,use_smooth=True):
 primary,secondary,blend=install_route_sky_766()
 if mode!='dusk' or not use_smooth:
  blend.inputs[0].default_value=0.;return {'mode':mode,'enabled':False}
 i=int(np.clip(np.searchsorted(skyZ,station)-1,0,len(skyZ)-2));t=float(np.clip((station-skyZ[i])/(skyZ[i+1]-skyZ[i]),0,1));t=t*t*(3-2*t)
 primary.image=bpy.data.images.load(str(skyRoot/skyAnchors[i]['file']),check_existing=True);secondary.image=bpy.data.images.load(str(skyRoot/skyAnchors[i+1]['file']),check_existing=True);blend.inputs[0].default_value=t
 return {'mode':mode,'enabled':True,'anchorPair':[i,i+1],'blendWeight':t}
