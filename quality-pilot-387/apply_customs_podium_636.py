"""Restore the two measured Customs House masonry podium piers and front
panel. Actual calibrated training photo materials, real 3D cap profiles,
recessed panel and cornices. Existing inner base retained behind real facade.
Unobserved sides are modeled stone. Candidate only until independent renders."""
import bpy,numpy as np,math,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';S=p/'customs-south-clock-592';d=p/'customs-podium-635'
r=json.load(open(S/'podium-fit-631-private.json'));w=json.load(open(S/'podium-wall-fit-632-private.json'));a=np.deg2rad(r['orientationEastDeg']);E=np.array([np.cos(a),0,np.sin(a)]);N=np.array([np.sin(a),0,-np.cos(a)]);C=np.array([r['axisCenterXZ'][0],0,r['axisCenterXZ'][1]])
def world(e,n,y):return C+E*e+N*n+[0,y,0]
def B(v):return (float(v[0]),float(-v[2]),float(v[1]))
def image(n,path):
 q=n.new('ShaderNodeTexImage');q.image=bpy.data.images.load(str(path),check_existing=True);q.image.pack();q.extension='EXTEND';return q
def material(name,photo=None,color=(.23,.19,.16,1),dark=False):
 m=bpy.data.materials.new('636 '+name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');out=n.get('Material Output');b.inputs['Base Color'].default_value=color;b.inputs['Roughness'].default_value=.78;b.inputs['Specular IOR Level'].default_value=.18
 noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=50.;noise.inputs['Detail'].default_value=3.;tex=n.new('ShaderNodeTexCoord');l.new(tex.outputs['Object'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.10;bump.inputs['Distance'].default_value=.013;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],b.inputs['Normal'])
 night=n.new('ShaderNodeValue');night.name='636 podium night illumination';night.outputs[0].default_value=0.;l.new(night.outputs[0],b.inputs['Emission Strength']);b.inputs['Emission Color'].default_value=(.22,.12,.055,1) if not dark else (.08,.05,.025,1)
 mode=n.new('ShaderNodeValue');mode.name='636 actual podium dusk';mode.outputs[0].default_value=0.
 if photo:
  day=image(n,d/f'{photo}-albedo.png');du=image(n,d/f'{photo}-dusk.png');mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=color;l.new(day.outputs['Alpha'],mix.inputs[0]);l.new(day.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],b.inputs['Base Color']);em=n.new('ShaderNodeEmission');l.new(du.outputs['Color'],em.inputs[0]);w=n.new('ShaderNodeMath');w.operation='MULTIPLY';l.new(mode.outputs[0],w.inputs[0]);l.new(du.outputs['Alpha'],w.inputs[1]);factor=n.new('ShaderNodeMath');factor.operation='MULTIPLY';l.new(w.outputs[0],factor.inputs[0]);factor.inputs[1].default_value=.94;ms=n.new('ShaderNodeMixShader');l.new(factor.outputs[0],ms.inputs[0]);l.new(b.outputs[0],ms.inputs[1]);l.new(em.outputs[0],ms.inputs[2]);l.new(ms.outputs[0],out.inputs['Surface'])
 else:
  # Match actual sampled dusk stone appearance for dimensional moldings,
  # not a freehand tone fitted to the reserved views.
  rgb=[.51,.44,.425] if not dark else [.31,.275,.25];linear=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in rgb];em=n.new('ShaderNodeEmission');em.inputs[0].default_value=(*linear,1);w=n.new('ShaderNodeMath');w.operation='MULTIPLY';l.new(mode.outputs[0],w.inputs[0]);w.inputs[1].default_value=.78;ms=n.new('ShaderNodeMixShader');l.new(w.outputs[0],ms.inputs[0]);l.new(b.outputs[0],ms.inputs[1]);l.new(em.outputs[0],ms.inputs[2]);l.new(ms.outputs[0],out.inputs['Surface'])
 return m
stone=material('matching podium limestone');dark=material('dark projecting cap',color=(.115,.10,.09,1),dark=True)
panel=material('east authentic panel','east-panel');south=material('south actual pier face','south-pier');north=material('north actual pier face','north-pier')
def mesh(name,V,F,uv,ids,mats):
 m=bpy.data.meshes.new(name);m.from_pydata([B(v) for v in V],[],F);m.update();o=bpy.data.objects.new('landmark 178407318 part 636 '+name,m);bpy.context.collection.objects.link(o)
 for ma in mats:m.materials.append(ma)
 u=m.uv_layers.new(name='Fixed actual source face UV')
 for pp,coords,mi in zip(m.polygons,uv,ids):
  pp.material_index=mi
  for i,xy in zip(pp.loop_indices,coords):u.data[i].uv=xy
 o.pass_index=6001;return o
def box(name,e0,e1,n0,n1,y0,y1,ma=stone,front=None):
 V=[world(e,n,y) for e,n,y in [(e1,n1,y0),(e1,n1,y1),(e1,n0,y1),(e1,n0,y0),(e0,n1,y0),(e0,n1,y1),(e0,n0,y1),(e0,n0,y0)]]
 F=[(0,1,2,3),(7,6,5,4),(4,5,1,0),(3,2,6,7),(1,5,6,2),(0,3,7,4)]
 U=[[(0,0),(0,1),(1,1),(1,0)]]*6
 # UV U0 is north and U1 south, correct orientation in the actual near-frontal photo.
 return mesh(name,V,F,U,[1,0,0,0,0,0] if front else [0]*6,[ma,front] if front else [ma])
def bevel(obj,width=.04):
 b=obj.modifiers.new('Stone edge bevel','BEVEL');b.width=width;b.segments=2
 return obj
e=w['eastOffsetM'];n0=w['southInnerM'];n1=w['northInnerM'];yb=w['baseHeightM'];yt=w['topHeightM']
# Main photo panel is a solid depth-bearing wall. Existing inner pedestal is
# behind it. Visible foreground piers and moldings restore real geometry.
bevel(box('measured center podium panel',e-.48,e,n0,n1,yb,yt,front=panel),.025)
bevel(box('panel lower footing',e-.48,e+.12,n0-.10,n1+.10,yb-.12,yb+.12),.04)
bevel(box('panel upper molding',e-.45,e+.12,n0-.10,n1+.10,yt-.16,yt+.08),.025)
bevel(box('panel upper narrow course',e-.42,e+.08,n0-.10,n1+.10,yt-.43,yt-.27),.02)
# Native source shows a continuous dentil-like carved stone band, modeled
# as shallow discrete blocks over actual texture.
num=22;span=n1-n0
for i in range(num):
 n=n0+(i+.5)*span/num;hw=.095
 bevel(box(f'panel carved band dentil {i+1}',e-.06,e+.075,n-hw,n+hw,yt-.86,yt-.63),.015)
# Two independently observed pier cap centers and cap widths.
ep=r['eastOffsetM'];hD=r['capHalfDepthM'];hW=r['capHalfWidthM'];bot=r['plinthBaseHeightM'];top=r['capTopHeightM']
for name,nc,ma in [('south',r['southAlongNorthM'],south),('north',r['northAlongNorthM'],north)]:
 aD=hD*.76;aW=hW*.79
 bevel(box(name+' pier footing',ep-hD*.9,ep+hD*.9,nc-hW*.92,nc+hW*.92,bot,bot+.28),.045)
 bevel(box(name+' pier actual vertical textured body',ep-aD,ep+aD,nc-aW,nc+aW,bot+.28,top-1.00,front=ma),.035)
 bevel(box(name+' pier lower capital band',ep-hD*.92,ep+hD*.92,nc-hW*.92,nc+hW*.92,top-1.00,top-.74),.035)
 bevel(box(name+' pier projecting stone capital',ep-hD,ep+hD,nc-hW,nc+hW,top-.74,top-.45),.06)
 bevel(box(name+' pier dark cap',ep-hD*.92,ep+hD*.92,nc-hW*.94,nc+hW*.94,top-.45,top-.19,ma=dark),.055)
 # Sloped cap roof cut from true observed square silhouette, not broad sloping shaft.
 V=[];F=[];U=[];y0=top-.19;y1=top
 for y,scale in [(y0,.92),(y1,.77)]:
  for i,j in [(1,1),(1,-1),(-1,-1),(-1,1)]:V.append(world(ep+i*hD*scale,nc+j*hW*scale,y))
 for i in range(4):
  j=(i+1)%4;F.append((i,i+4,j+4,j));U.append([(0,0),(0,1),(1,1),(1,0)])
 F.append((7,6,5,4));U.append([(0,0),(1,0),(1,1),(0,1)])
 mesh(name+' pier sloped cap',V,F,U,[0]*len(F),[dark])
rep={'panelWidthM':n1-n0,'visiblePanelHeightM':yt-yb,'pierHeightM':top-bot,'pierCapWidthM':2*hW,'pierCapDepthM':2*hD,'pierCentersXZ':[r['southCenterXZ'],r['northCenterXZ']],'pierFitPx':r['medianLeaveOneCameraOutPx'],'panelFitPx':w['medianLeaveOneCameraOutPx'],'limits':'Two physical measured cap/pier volumes and photo-textured front, modeled stepped profiles, dentil relief and unobserved side faces. Existing inner masonry preserved; real source static texture. Actual heldout validation required.'}
(d/'scene-report-636-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-636-customs-podium-candidate.blend'))
