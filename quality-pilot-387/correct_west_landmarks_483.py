"""Correct two historic landmark upper structures to actual measured features.
Preserve base building shells/major facade geometry, adjust only upper tower
and dome geometry in measured coordinates. Actual rectified clock disk and
approximate side dials. Dusk/night lighting toggle explicit."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';rep=json.load(open(p/'west-landmarks-483-fit.json'));face=json.load(open(p/'west-clock-483-face-report.json'))
clockCenter=np.array(rep['customsFrontClockCenter']['worldM']);axis=np.array(rep['customsFlagpoleBase']['worldM']);newaxis=np.array([axis[0],-axis[2]]);oldaxis=np.array([-57.35,-119.56]);dome=np.array(rep['hsbcLanternBase']['worldM']);oldDome=np.array([-51.53,-191.98]);newDome=np.array([dome[0],-dome[2]])
def change(o,kind,part):
 M=o.matrix_world.copy();inv=M.inverted();V=np.array([M@v.co for v in o.data.vertices]);Z=V[:,2].copy();xy=V[:,:2].copy()
 if kind=='customs':
  if part in (16,18):o.hide_render=True;o.hide_viewport=True;return
  dist=np.linalg.norm(xy-oldaxis,axis=1);w=np.clip((Z-34.)/12.,0,1);w=w*w*(3-2*w)
  if part==3:w*=np.clip((16.-dist)/4.,0,1)
  shrink=np.clip((Z-45)/9.,0,1)*.34*w;xy=(xy-oldaxis)*(1.-shrink[:,None])+oldaxis+(newaxis-oldaxis)*w[:,None]
  dz=np.interp(Z,[34.,56.3,70.2,80.],[0.,clockCenter[1]-56.3,axis[1]-70.2,axis[1]-70.2]);Z+=dz*w
 else:
  dist=np.linalg.norm(xy-oldDome,axis=1)
  if part==3:w=np.clip((Z-26.0)/5.,0,1)*np.clip((16.-dist)/5.,0,1)
  else:w=np.ones(len(V))
  xy+=(newDome-oldDome)*w[:,None];Z+=np.clip((Z-26.6)/(46.6-26.6),0,1.3)*(dome[1]-46.6)*w
 V[:,:2]=xy;V[:,2]=Z
 for i,v in enumerate(V):o.data.vertices[i].co=inv@Vector(v)
 o.data.update();o.pass_index=6001 if kind=='customs' else 6002
 for i,ma in enumerate(o.data.materials):
  if not ma:continue
  x=ma.copy();x.name=f'landmark corrected {kind} 483 part {part}';o.data.materials[i]=x
  for s in ['day','dusk']:
   n=x.node_tree.nodes.get('Near west '+s+' toggle 458')
   if n:n.name='disabled old moved landmark '+s;n.outputs[0].default_value=0.
for kind,id,parts in [('customs','178407318',[3,13,14,15,16,17,18,19,20]),('hsbc','178407325',[3,4,5,6,7,8,9])]:
 for part in parts:change(bpy.data.objects[f'landmark {id} part {part}'],kind,part)
# Actual source rectified clock dial. Front center and radius fitted, other
# faces share design and approximate tower axis. Preserve true 3D circular disc.
ma=bpy.data.materials.new('Customs measured clock dial 483');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(p/'west-landmarks-483/clock-face-dusk.png'));im.extension='CLIP';sat=n.new('ShaderNodeHueSaturation');sat.inputs['Saturation'].default_value=.25;sat.inputs['Value'].default_value=.76;l.new(im.outputs['Color'],sat.inputs['Color']);l.new(sat.outputs[0],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.60;em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(im.outputs['Color'],em.inputs[0]);mode=n.new('ShaderNodeValue');mode.name='Customs measured lit dial toggle 483';mode.outputs[0].default_value=1.;mix=n.new('ShaderNodeMixShader');l.new(mode.outputs[0],mix.inputs[0]);l.new(bs.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
N=np.array(face['faceNormalWorld']);U=np.array([0.,1.,0.]);tan=np.cross(U,N);tan/=np.linalg.norm(tan);radius=face['estimatedRadiusM'];dist=np.linalg.norm((clockCenter-axis)[[0,2]]);centerAxis=np.array([axis[0],clockCenter[1],axis[2]])
for i,d in enumerate([N,tan,-N,-tan]):
 t=np.cross(U,d);t/=np.linalg.norm(t);C=(clockCenter.copy() if i==0 else centerAxis+dist*d)+d*.09
 pts=[C];uv=[(.5,.5)];F=[]
 for j in range(96):
  a=2*math.pi*j/96;pts.append(C+radius*(math.cos(a)*t+math.sin(a)*U));uv.append((.5+.5*math.cos(a),.5+.5*math.sin(a)))
 for j in range(96):F.append((0,1+j,1+(j+1)%96))
 B=[(x,-z,y) for x,y,z in pts];me=bpy.data.meshes.new('actual circular clock face 483');me.from_pydata(B,[],F);me.update();o=bpy.data.objects.new('corrected clock face 483 '+str(i),me);bpy.context.collection.objects.link(o);me.materials.append(ma);u=me.uv_layers.new(name='UVMap');ix=np.empty(len(me.loops),'i4');me.loops.foreach_get('vertex_index',ix);u.data.foreach_set('uv',np.array(uv,'f4')[ix].ravel());o.pass_index=6001
data={'clockCenterWorldM':clockCenter.tolist(),'clockRadiusM':radius,'towerAxisWorldM':axis.tolist(),'hsbcDomeAxisLanternBaseWorldM':dome.tolist(),'towerAxisTranslationM':(newaxis-oldaxis).tolist(),'domeAxisTranslationM':(newDome-oldDome).tolist(),'limits':'Upper structures aligned to measured features; existing other geometry retained, approximate side dials and materials, actual texture source public training. Unseen details estimated.'};(p/'west-landmarks-483-scene-report.json').write_text(json.dumps(data,indent=2));print(data,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-483-corrected-landmarks-geometry.blend'))
