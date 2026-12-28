"""Alternative to filtered bump textures: analytic world-space wave
height-field derivatives, summed across six modeled noncommensurate
wind/capillary wave components. The shader receives the normalized physical
height-field surface normal. No source pixels, displacement, or geometry change.
Wave parameters approximate, not a measured hydrodynamic reconstruction."""
import bpy,math,json
def apply_analytic():
 m=bpy.data.materials['1689 physical Huangpu satin-ripple'];nt=m.node_tree;nd=nt.nodes;ln=nt.links;p=next(n for n in nd if n.type=='BSDF_PRINCIPLED');assert p.inputs['Normal'].links[0].from_node.name=='Bump.002'
 geo=nd.new('ShaderNodeNewGeometry');geo.name='2004 analytic water position'
 # Wavelength (m), height amplitude (m), wave direction radians from cross-river X, phase.
 components=[(2.17,.045,.30,.23),(1.13,.027,-.17,1.87),(.73,.015,.42,4.1),(.41,.008,-.25,2.7),(.249,.004,.12,5.1),(.137,.0016,-.36,.97)]
 sx=None;sy=None
 def op(operation,a,b=None):
  n=nd.new('ShaderNodeMath');n.operation=operation
  for i,q in enumerate([a,b]):
   if q is None:continue
   if isinstance(q,(float,int)):n.inputs[i].default_value=float(q)
   else:ln.new(q,n.inputs[i])
  return n.outputs[0]
 for wav,amp,angle,phase in components:
  k=2*math.pi/wav;dx=math.cos(angle);dy=math.sin(angle)
  n=nd.new('ShaderNodeVectorMath');n.operation='DOT_PRODUCT';n.inputs[1].default_value=(k*dx,k*dy,0);ln.new(geo.outputs['Position'],n.inputs[0])
  q=op('COSINE',op('ADD',n.outputs['Value'],phase))
  ax=op('MULTIPLY',q,-amp*k*dx);ay=op('MULTIPLY',q,-amp*k*dy)
  sx=ax if sx is None else op('ADD',sx,ax);sy=ay if sy is None else op('ADD',sy,ay)
 comb=nd.new('ShaderNodeCombineXYZ');ln.new(sx,comb.inputs['X']);ln.new(sy,comb.inputs['Y']);comb.inputs['Z'].default_value=1
 n=nd.new('ShaderNodeVectorMath');n.operation='NORMALIZE';n.name='2004 analytic wave surface normal';ln.new(comb.outputs[0],n.inputs[0]);ln.new(n.outputs[0],p.inputs['Normal'])
 return {'geometryChanged':False,'originalColorPreserved':True,'waveComponents':[{'wavelengthM':a,'heightAmplitudeM':b,'directionRadians':c,'phaseRadians':d}for a,b,c,d in components],'sumPotentialSlope':sum(2*math.pi*b/a for a,b,_,_ in components),'limits':'Physical normalized analytic height-field normal, modeled wave parameters, no actual time-varying water displacement or measured wave dynamics.'}
