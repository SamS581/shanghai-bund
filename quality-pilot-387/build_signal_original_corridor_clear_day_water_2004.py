"""Clear-day physically shaded turbid river appearance: source-informed gray
color and elongated small ripples. Use existing physical river surfaces only;
no water level, terrain, or coastline change. Surface is an inferred optical
material, not recovered water BRDF/motion/spectrum.
"""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'original-corridor-clear-day-water-prep-private.json'));assert D['trainingPhotos']==2;rgb=np.asarray(D['medianEncodedRGB']);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
 m=bpy.data.materials.new('2004 clear day source-informed turbid river optical material');m.use_nodes=True;nt=m.node_tree;N,L=nt.nodes,nt.links;P=N.get('Principled BSDF');P.inputs['Base Color'].default_value=(*np.clip(lin*.78,0,1),1.);P.inputs['IOR'].default_value=1.333;P.inputs['Roughness'].default_value=.21;P.inputs['Metallic'].default_value=0.;P.inputs['Transmission Weight'].default_value=.04;P.inputs['Specular IOR Level'].default_value=.48;T=N.new('ShaderNodeTexCoord')
 # Along-river oriented irregular horizontal wave crests, no repeated sine
 # strip or motion. Surface measurements support greater vertical than
 # horizontal image variation, but actual wavelengths are not measured.
 V=N.new('ShaderNodeVectorMath');V.operation='MULTIPLY';V.inputs[1].default_value=(.85,3.8,1.);L.new(T.outputs['Object'],V.inputs[0]);n=N.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=2.2;n.inputs['Detail'].default_value=3.;n.inputs['Roughness'].default_value=.56;L.new(V.outputs[0],n.inputs['Vector']);b=N.new('ShaderNodeBump');b.inputs['Strength'].default_value=.30;b.inputs['Distance'].default_value=.038;L.new(n.outputs['Fac'],b.inputs['Height']);V2=N.new('ShaderNodeVectorMath');V2.operation='MULTIPLY';V2.inputs[1].default_value=(2.7,7.5,1.);L.new(T.outputs['Object'],V2.inputs[0]);fine=N.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=5.5;fine.inputs['Detail'].default_value=2.;L.new(V2.outputs[0],fine.inputs['Vector']);b2=N.new('ShaderNodeBump');b2.inputs['Strength'].default_value=.16;b2.inputs['Distance'].default_value=.008;L.new(b.outputs['Normal'],b2.inputs['Normal']);L.new(fine.outputs['Fac'],b2.inputs['Height']);L.new(b2.outputs['Normal'],P.inputs['Normal'])
 out=[]
 for name in ('2004 public-map north scenic water','1691 separate physical trial water datum','2004 supported near-river geometric ripple pilot'):
  ob=bpy.data.objects.get(name)
  if not ob or ob.type!='MESH' or ob.hide_render:continue
  previous=[m.name for m in ob.data.materials if m];ob.data=ob.data.copy();ob.data.materials.clear();ob.data.materials.append(m)
  for p in ob.data.polygons:p.material_index=0
  out.append(dict(object=name,priorMaterialCount=len(previous)))
 assert out,'No matching physical river surfaces';return dict(sourceTrainingPhotos=D['trainingPhotos'],sourceWaterPixels=D['sourceSamples'],sourceMedianRGB=D['medianEncodedRGB'],sourceContrast=D['medianHighpassContrast'],sourceVerticalHorizontalGradient=D['medianVerticalToHorizontalGradient'],roughness=.21,sourceWaterSurfaces=out,limits='Source-informed representative water color and inferred anisotropic irregular ripples with clear-day reflection. Exact site BRDF, flow, illumination and wavelength not measured. Same physical water geometry. Actual visual comparison required.')
