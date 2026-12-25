"""Physical river normal candidate anchored to observed metric texture scales.

The 1127 source-only radiance correlation scales are not wavelengths or
measured wave heights. Use them as approximate target spatial scales for a
nonrepeating multi-direction, multiscale normal field. Preserve all prior
water color, geometry, IOR and actual physical lighting. Test day/dusk/night.
"""
import bpy,json,math,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'metric-river-1127';r=json.load(open(d/'report-1127-public.json'))
cross=float(r['medianCrossCorrM']);along=float(r['medianAlongCorrM']);ratio=float(r['medianRatioAlongToCross']);assert .10<cross<.55 and .15<along<.70
ma=bpy.data.materials['rough Huangpu water'];n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF')
# Existing shader is not discarded; only the normal and roughness links are
# replaced in this isolated candidate, preserving the albedo mode hook.
for key in ['Normal','Roughness']:
    for link in list(bs.inputs[key].links):l.remove(link)
def scalar(op,a,b=0.):
    q=n.new('ShaderNodeMath');q.name='1128 '+op;q.operation=op
    for i,v in enumerate([a,b]):
        if isinstance(v,(float,int,np.floating,np.integer)):q.inputs[i].default_value=float(v)
        else:l.new(v,q.inputs[i])
    return q.outputs[0]
def vec(op,a,b):
    q=n.new('ShaderNodeVectorMath');q.name='1128 '+op;q.operation=op;l.new(a,q.inputs[0]);q.inputs[1].default_value=b
    return q.outputs['Value' if op=='DOT_PRODUCT' else 'Vector']
def noise(x,scale,detail):
    q=n.new('ShaderNodeTexNoise');q.name='1128 wave packet';q.inputs['Scale'].default_value=scale;q.inputs['Detail'].default_value=detail;q.inputs['Roughness'].default_value=.52;l.new(x,q.inputs['Vector']);return q.outputs['Fac']
P=n.new('ShaderNodeNewGeometry').outputs['Position'];rng=np.random.default_rng(1128)
# The observed positive radiance correlation length includes the grid pitch
# and is not a wave period. Choose bounded candidate spatial bands about
# 2–5x that scale; spread frequencies/orientations and low-frequency phase
# so no one regular stripe dominates. RMS slope is an assumed test value.
modes=[];height=0.;phase=noise(P,.34,2.);N=14;slope=.145
for i in range(N):
    theta=float(rng.uniform(-math.pi,math.pi))
    # Larger source alongshore correlation: wavevectors slightly compressed
    # along shore. World Blender axes x across river, y along it.
    kdir=np.array([math.cos(theta),math.sin(theta)/max(1.,ratio),0.])
    wavelength=float(rng.uniform(.43,1.30)) if i<11 else float(rng.uniform(.18,.32))
    k=2*math.pi/wavelength;amp=float(slope/math.sqrt(N)/k)*(1.15 if i<11 else .60)
    offset=float(rng.uniform(0,2*math.pi))
    ph=scalar('ADD',scalar('MULTIPLY',vec('DOT_PRODUCT',P,tuple(kdir)),k),scalar('ADD',offset,scalar('MULTIPLY',phase,.8+(.1*(i%4)))))
    a=scalar('MULTIPLY',scalar('SINE',ph),amp);height=scalar('ADD',height,a)
    modes.append({'nominalPeriodM':wavelength,'angleRad':theta,'inferredHeightAmplitudeM':amp})
micro=scalar('MULTIPLY',scalar('SUBTRACT',noise(vec('MULTIPLY',P,(1.,1./max(1.,ratio),1)),7.,1.5),.5),.0021);height=scalar('ADD',height,micro)
bump=n.new('ShaderNodeBump');bump.name='1128 metric multi-mode river normal';bump.inputs['Strength'].default_value=.96;bump.inputs['Distance'].default_value=1.;l.new(height,bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
rough_floor=n.new('ShaderNodeValue');rough_floor.name='1128 mode rough floor';rough_span=n.new('ShaderNodeValue');rough_span.name='1128 mode rough span';rough=scalar('ADD',rough_floor.outputs[0],scalar('MULTIPLY',phase,rough_span.outputs[0]));l.new(rough,bs.inputs['Roughness'])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
    prev(m)
    # A single geometry/normal field; mild apparent roughness range tests
    # represent unresolved microglints, not measured time-of-day sea state.
    rough_floor.outputs[0].default_value={'day':.050,'dusk':.042,'night':.034}[m]
    rough_span.outputs[0].default_value={'day':.035,'dusk':.028,'night':.025}[m]
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1128-public.json').write_text(json.dumps({'material':ma.name,'sourceRadianceCrossCorrM':cross,'sourceRadianceAlongCorrM':along,'metricAnisotropy':ratio,'inferredSlopeTarget':slope,'modes':modes,'limits':'Physical normal candidate based on observed radiance spatial scales, wave amplitudes/periods inferred, not surveyed. Original albedo, physical geometry and lighting unchanged. Actual evaluation required.'},indent=2));print('1128 multi-scale normal',len(modes),cross,along,flush=True)
