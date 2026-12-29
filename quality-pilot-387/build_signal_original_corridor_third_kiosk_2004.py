"""Source-triangulated white and navy mobile service booth. Observable body
shape and two opaque paint panels from training source, roof/chassis/windows
and interior inferred. No identified people or source window pixels."""
import bpy,numpy as np,json,runpy
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material']
def build(illuminated=False):
 D=json.load(open(R/'original-corridor-third-kiosk-fit-private.json'));P=np.array(D['points']);B=np.array(D['rearLeft']);W=D['widthM'];L=D['depthM'];H=D['whiteBodyHeightM'];O=(P[2]+P[3])/2;O[:2]=P[2,:2];O[2]=np.mean(P[2:,2]);X=P[1]-P[0];X[2]=0;X/=np.linalg.norm(X);Y=B[0]-P[0];Y[2]=0;Y-=X*(X@Y);Y/=np.linalg.norm(Y);Z=np.array([0.,0.,1.]);s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();a=O+X*W*.5+Y*L*.5;ok,pt,n,ix,ob,m=s.ray_cast(dep,Vector(a+Z*.9),Vector((0,0,-1)),distance=4)
 assert ok and 'regional landward extension paving' in ob.name,(ob.name if ok else 'no ground');bottom=pt.z-O[2];assert -.0>bottom>-1.5
 white=material('2004 booth white enamel',(.68,.69,.70),.38);navy=material('2004 booth navy blue steel',(.016,.032,.065),.33,.22);rubber=material('2004 booth black rubber',(.025,.026,.027),.77);frame=material('2004 booth dark window gasket',(.032,.034,.034),.46);glass=material('2004 booth reflective glazing',(.08,.10,.10),.14,.12);pr=glass.node_tree.nodes.get('Principled BSDF');pr.inputs['Transmission Weight'].default_value=.22 if not illuminated else .78
 if illuminated:pr.inputs['Base Color'].default_value=(.27,.34,.35,1);pr.inputs['Metallic'].default_value=.02
 metal=material('2004 booth brushed wheel fittings',(.17,.18,.19),.42,.65)
 def point(x,y,z):return O+X*x+Y*y+Z*z
 def box(name,x0,x1,y0,y1,z0,z1,mat,bev=.01):
  vv=[point(x,y,z) for z in (z0,z1)for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))];o=mesh('2004 kiosk '+name,vv,[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],mat)
  if bev:
   mod=o.modifiers.new('Small enamel edge radius','BEVEL');mod.width=bev;mod.segments=2
  return o
 base=bottom+.10;box('navy lower chassis',.025,W-.025,.025,L-.025,base,0.,navy,.047)
 box('upper chassis top seam',-.004,W+.004,-.004,L+.004,-.055,.012,navy,.008)
 # lower opaque panels extend below front and side windows.
 cut=H*.40;box('white lower opaque body',0,W,0,L,0,cut,white,.022)
 # Four glazing panels and physically separate enamel frames.
 thickness=.045;rim=.07;z0=cut+.035;z1=H-.095
 for side,x0,x1,y0,y1 in [('front',0,W,-.015,.04),('rear',0,W,L-.04,L+.015)]:
  box(side+' glazing inset',x0+rim,x1-rim,y0+.016,y1-.012,z0,z1,glass,.015)
  for x in (0,W-rim):box(side+' upright enamel',x,x+rim,y0,y1,cut,H,white,.008)
  box(side+' top transom',0,W,y0,y1,z1,H,frame,.012);box(side+' window sill',0,W,y0,y1,cut-.01,z0,white,.007)
 for side,x0,x1 in [('left',-.015,.04),('right',W-.04,W+.015)]:
  box(side+' glazing inset',x0+.012,x1-.016,rim,L-rim,z0,z1,glass,.015)
  box(side+' top transom',x0,x1,0,L,z1,H,frame,.012)
  box(side+' window sill',x0,x1,0,L,cut-.01,z0,white,.007)
  for y in (0,L-rim):box(side+' upright enamel',x0,x1,y,y+rim,cut,H,white,.008)
 # White panel photo-derived opaque trim only.
 def panel(side,xy):
  m=material('2004 booth actual opaque '+side+' finish',(.7,.7,.7),.44);N,L0=m.node_tree.nodes,m.node_tree.links;T=N.new('ShaderNodeTexImage');T.image=bpy.data.images.load(str(R/f'original-corridor-third-kiosk-{side}-opaque-private.jpg'),check_existing=True);T.image.pack();U=N.new('ShaderNodeUVMap');U.uv_map='Kiosk panel';L0.new(U.outputs[0],T.inputs['Vector']);L0.new(T.outputs['Color'],N.get('Principled BSDF').inputs['Base Color']);o=mesh('2004 kiosk actual '+side+' opaque panel',[point(x,y,z) for x,y,z in xy],[[0,1,2,3]],m);uv=o.data.uv_layers.new(name='Kiosk panel');uv.data.foreach_set('uv',np.array([[0,0],[1,0],[1,1],[0,1]],np.float32).ravel())
 panel('front',[(.045,-.004,.028),(W-.045,-.004,.028),(W-.045,-.004,cut-.02),(.045,-.004,cut-.02)])
 panel('left',[(-.004,L-.04,.028),(-.004,.04,.028),(-.004,.04,cut-.02),(-.004,L-.04,cut-.02)])
 # tapered blue cap, broad dark eaves with shallow slope.
 v=[point(x,y,z)for z,margin in [(H+.035,.105),(H+.135,.025)]for x,y in ((-margin,-margin),(W+margin,-margin),(W+margin,L+margin),(-margin,L+margin))];roof=mesh('2004 kiosk shallow overhanging navy roof',v,[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],navy);b=roof.modifiers.new('Roof folded edge','BEVEL');b.width=.016;b.segments=2
 # modeled interior bench/counter, framed window mullion, lower wheels.
 box('interior dark floor',.07,W-.07,.07,L-.07,cut-.05,cut+.02,frame,.006)
 box('interior console trim',.09,W-.09,L-.19,L-.08,cut+.09,cut+.19,frame,.008)
 for x in (.16,W-.16):
  for y in (.11,L-.11):
   bpy.ops.mesh.primitive_cylinder_add(vertices=20,radius=.087,depth=.065,location=point(x,y,bottom+.087));o=bpy.context.object;o.name='2004 kiosk dark small wheel';o.rotation_euler=Vector(X).to_track_quat('Z','Y').to_euler();o.data.materials.append(rubber)
 # Distinct small front latch, blue chassis metallic emblem (not actual exact lettering).
 box('front latch',W*.47,W*.55,-.025,-.005,cut-.015,cut+.018,metal,.006)
 if illuminated:
  # Warm visible interior from source, no source window pixels or occupants.
  glow=material('2004 kiosk warm ceiling diffuser',(.86,.77,.55),.36,0.,2.0)
  box('interior ceiling warm diffuser',.16,W-.16,.16,L-.16,H-.084,H-.064,glow,.006)
  ld=bpy.data.lights.new('2004 kiosk inferred warm ceiling light','AREA');ld.energy=12.;ld.color=(1.,.77,.52);ld.shape='DISK';ld.size=.40;lo=bpy.data.objects.new(ld.name,ld);bpy.context.collection.objects.link(lo);lo.location=point(W*.5,L*.5,H-.11);lo.rotation_euler=(0,0,0)
  box('interior small neutral desk',.10,W-.10,L*.52,L-.13,cut+.18,cut+.24,white,.009)
  box('front dark navy lower trim',.07,W-.07,-.018,-.006,base+.10,base+.15,frame,.009)
 bpy.context.view_layer.update();return dict(illuminatedInterior=illuminated,frontWidthM=W,depthM=L,whiteBodyHeightM=H,groundToRoofM=H+.135-bottom,trainingMedianPx=float(np.median([q['trainingMedianPx']for q in D['audit']])),reservedMedianPx=float(np.median([q['reservedMedianPx']for q in D['audit']])),limits='Observed booth body and opaque paint, rest modeled; mobile object not guaranteed present every date.')
