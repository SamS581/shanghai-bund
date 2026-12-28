"""Reversible physical water material trial. Keep existing color, Fresnel,
lighting, geometry, and emissive contribution; replace only near-flat active
normal chain with directionally elongated multi-scale wind/capillary ripples.
Parameters are modeled, not measured wave amplitudes or dynamics."""
import bpy,sys,json
from pathlib import Path
MAT='1689 physical Huangpu satin-ripple'
def apply_ripples(stronger=False):
    m=bpy.data.materials[MAT];nt=m.node_tree;nd=nt.nodes;links=nt.links
    bs=next(n for n in nd if n.type=='BSDF_PRINCIPLED')
    assert bs.inputs['Normal'].is_linked
    assert bs.inputs['Normal'].links[0].from_node.name=='Bump.002', "Trial requires unchanged selected material"
    old=bs.inputs['Normal'].links[0].from_node.name
    geo=nd.new('ShaderNodeNewGeometry');geo.name='2004 water world direction';geo.label='World-space physical river ripple coordinates'
    layers=[
      ('broad wind swell',(1.1,.30,.15),.62,2.0,.55,.10,.55),
      ('directional wind ripples',(2.2,.46,.20),1.10,3.0,.56,.073,.80),
      ('fine capillary ridges',(3.5,.75,.30),4.20,2.0,.50,.009,.65)
    ]
    if stronger:
        layers=[(a,b,c,d,e,g*factor,h) for (a,b,c,d,e,g,h),factor in zip(layers,(2.3,2.4,2.5))]
    nrm=None
    for j,(label,scale,freq,detail,rough,dist,strength) in enumerate(layers):
       vec=nd.new('ShaderNodeVectorMath');vec.operation='MULTIPLY';vec.name='2004 '+label+' direction';vec.inputs[1].default_value=scale
       links.new(geo.outputs['Position'],vec.inputs[0])
       noise=nd.new('ShaderNodeTexNoise');noise.name='2004 '+label+' height';noise.noise_dimensions='3D';noise.inputs['Scale'].default_value=freq;noise.inputs['Detail'].default_value=detail;noise.inputs['Roughness'].default_value=rough
       links.new(vec.outputs[0],noise.inputs['Vector'])
       bump=nd.new('ShaderNodeBump');bump.name='2004 '+label+' normal';bump.inputs['Distance'].default_value=dist;bump.inputs['Strength'].default_value=strength;links.new(noise.outputs['Fac'],bump.inputs['Height'])
       if nrm: links.new(nrm,bump.inputs['Normal'])
       nrm=bump.outputs['Normal']
       vec.location=(-1000,-300*j);noise.location=(-770,-300*j);bump.location=(-510,-300*j)
    links.new(nrm,bs.inputs['Normal'])
    if stronger:
        # Wind-aligned local surface roughness, keeps base color and emission fixed.
        vec=nd.new('ShaderNodeVectorMath');vec.operation='MULTIPLY';vec.name='2004 inter-ripple roughness direction';vec.inputs[1].default_value=(2.0,.38,.20);links.new(geo.outputs['Position'],vec.inputs[0])
        noise=nd.new('ShaderNodeTexNoise');noise.name='2004 wind ripple roughness';noise.inputs['Scale'].default_value=1.5;noise.inputs['Detail'].default_value=2.;links.new(vec.outputs[0],noise.inputs['Vector'])
        r=nd.new('ShaderNodeMapRange');r.name='2004 bounded physical water roughness';r.clamp=True;r.inputs['From Min'].default_value=.15;r.inputs['From Max'].default_value=.85;r.inputs['To Min'].default_value=.065;r.inputs['To Max'].default_value=.18;links.new(noise.outputs['Fac'],r.inputs['Value']);links.new(r.outputs['Result'],bs.inputs['Roughness'])
    return {'materialName':MAT,'priorActiveNormal':old,'newActiveNormal':nrm.node.name,'layers':[{'description':s[0],'worldScale':s[1],'noiseScale':s[2],'detail':s[3],'roughness':s[4],'bumpDistance':s[5],'bumpStrength':s[6]} for s in layers], 'geometryChanged':False,'colorChanged':False,'roughnessChanged':bool(stronger),'limits':'Modeled directional water-normal field; no claim of measured wave shape or live hydrodynamics. Validate source-only water-region appearance and walking views.'}
if __name__=='__main__':
    report=apply_ripples(stronger="--stronger" in sys.argv);print(json.dumps(report),flush=True)
    if '--save-as' in sys.argv:
        out=Path(sys.argv[sys.argv.index('--save-as')+1]);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)
