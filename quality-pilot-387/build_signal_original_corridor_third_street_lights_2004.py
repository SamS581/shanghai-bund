"""Warm historic street lighting candidate, triangulated training-only light
cores manually checked as street/outdoor illumination in multiple views.
Lamp post/arms, shade and source powers are plausible inferred geometry,
not measured electrical specifications or an exact fixture scan."""
import bpy,json,numpy as np,runpy
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));material=M['material']
def build():
 D=json.load(open(R/'original-corridor-third-street-light-cores-private.json'));sel=json.load(open(R/'original-corridor-third-street-light-selection-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();Z=np.array([0.,0.,1.]);dark=material('2004 inferred lower-street warm lamp dark iron',(.027,.029,.025),.46,.6);shade=material('2004 inferred lower-street enamel shade',(.15,.14,.12),.42,.5);glow=material('2004 observed warm core approximate diffuser',(.98,.72,.39),.28,0.,7.0)
 def rod(n,a,b,r,m):
  a,b=Vector(a),Vector(b);v=b-a;bpy.ops.mesh.primitive_cylinder_add(vertices=14,radius=r,depth=v.length,location=(a+b)/2);o=bpy.context.object;o.name='2004 lower street '+n;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.data.materials.append(m)
 out=[];sk=[]
 for group in sel:
  cores=[D[int(i)]for i in group];P=np.array([q['positionWorld'] for q in cores]);assert all(q['supportViews']>=5 for q in cores);mid=P.mean(0);ok,pt,n,ix,obj,M0=s.ray_cast(dep,Vector(mid-Z*.3),Vector((0,0,-1)),distance=14.)
  if not ok or abs(n.z)<.65 or not 3.0<mid[2]-pt.z<11.0 or any(k in obj.name.lower()for k in ('roof','tree','canopy','wall','vessel','water','shrub','building','visitor','rail')) or not any(k in obj.name.lower() for k in ('road','street','ground','terrain','sidewalk','asphalt','plaza','paving')):
   sk.append(dict(count=len(group),reason='No consistent supporting horizontal ground surface',hit=obj.name if ok else None));continue
  g=np.array(pt);upper=mid-Z*.20;rod('inferred cast iron lamp stem',g,upper,.09,dark);rod('short base collar',g,g+Z*.50,.135,dark)
  for p in P:
   if np.linalg.norm(p-upper)>.25:rod('inferred cross arm',upper,p-Z*.125,.04,dark)
   bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,radius=.18,location=p);o=bpy.context.object;o.name='2004 lower street observed warm light core';o.scale=(1,1,.72);o.data.materials.append(glow)
   bpy.ops.mesh.primitive_cone_add(vertices=20,radius1=.24,radius2=.10,depth=.15,location=p+Z*.17);o=bpy.context.object;o.name='2004 lower street inferred shallow shade';o.data.materials.append(shade)
   l=bpy.data.lights.new('2004 lower street approximate warm area',type='POINT');l.energy=430.;l.color=(1.,.68,.35);l.shadow_soft_size=.28;ob=bpy.data.objects.new(l.name,l);s.collection.objects.link(ob);ob.location=Vector(p-Z*.12)
  out.append(dict(cores=len(group),heightM=float(mid[2]-pt.z),groundSurface=obj.name,trainingViews=[q['supportViews']for q in cores],medianReprojectionPx=[q['medianPx']for q in cores]))
 bpy.context.view_layer.update();return dict(streetLightGroups=len(out),emitterCount=sum(q['cores']for q in out),groups=out,rejected=sk,limits='Source warm lamp-like cores, physical support required; lamp morphology and radiometric power inferred. Dusk visual trial only.')
