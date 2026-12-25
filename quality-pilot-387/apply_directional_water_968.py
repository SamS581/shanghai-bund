"""Physical directional Huangpu wave candidate: retain mapped water geometry,
existing color, reflection sources and IOR 1.333. Replace isotropic high
frequency normal stack with coherent overlapping long and capillary waves in
world meters. Wave dimensions/phase are inferred, not surveyed. Source-only
image statistics establish visual direction, not exact world-spectrum parameters."""
from pathlib import Path
import bpy,json,math
p=Path.cwd()/'quality-pilot-387'
ma=bpy.data.materials['rough Huangpu water'];n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF')
for socket in ('Normal','Roughness'):
 for x in list(bs.inputs[socket].links):l.remove(x)
def mathop(op,a,b=0.):
 q=n.new('ShaderNodeMath');q.name='968 '+op;q.operation=op
 for i,v in enumerate((a,b)):
  if isinstance(v,(float,int)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def vecop(op,a,b):
 q=n.new('ShaderNodeVectorMath');q.name='968 '+op;q.operation=op;l.new(a,q.inputs[0]);q.inputs[1].default_value=b;return q.outputs['Value' if op=='DOT_PRODUCT' else 'Vector']
def noise(P,scale,detail):
 q=n.new('ShaderNodeTexNoise');q.name='968 directional phase';q.inputs['Scale'].default_value=scale;q.inputs['Detail'].default_value=detail;q.inputs['Roughness'].default_value=.45;l.new(P,q.inputs['Vector']);return q.outputs['Fac']
P=n.new('ShaderNodeNewGeometry').outputs['Position']
phase=noise(vecop('MULTIPLY',P,(.45,.32,1.)),.9,2.)
# Lightly crossing gravity waves, fronts broadly aligned with shoreline.
def wave(angle,wl,amp,offset):
 d=(math.cos(angle),math.sin(angle),0.)
 k=mathop('MULTIPLY',vecop('DOT_PRODUCT',P,d),2*math.pi/wl)
 k=mathop('ADD',k,mathop('ADD',mathop('MULTIPLY',phase,1.25),offset))
 return mathop('MULTIPLY',mathop('SINE',k),amp)
a=wave(.13,1.3,.035,.2);b=wave(-.32,.56,.012,2.1);c=wave(.48,.31,.0045,1.4)
micro=noise(vecop('MULTIPLY',P,(3.,.9,1.)),4.5,1.5);micro=mathop('MULTIPLY',mathop('SUBTRACT',micro,.5),.0028)
height=mathop('ADD',mathop('ADD',a,b),mathop('ADD',c,micro))
bump=n.new('ShaderNodeBump');bump.name='968 directional water normal';bump.inputs['Strength'].default_value=.85;bump.inputs['Distance'].default_value=1.;l.new(height,bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
rough=mathop('ADD',.055,mathop('MULTIPLY',phase,.05));l.new(rough,bs.inputs['Roughness'])
report={'material':ma.name,'ior':float(bs.inputs['IOR'].default_value),'waves':[{'wavelengthM':1.3,'amplitudeM':.035,'angle rad':.13},{'wavelengthM':.56,'amplitudeM':.012,'angle rad':-.32},{'wavelengthM':.31,'amplitudeM':.0045,'angle rad':.48}],'microHeightM':.0028,'roughnessRange':[.055,.105],'limits':'Physically plausible assumed wave scales and direction, not bathymetric survey. Existing actual color and skyline reflection mechanisms untouched. Independent actual sample render before selection.'}
(p/'water-texture-967/wave-candidate-968-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
