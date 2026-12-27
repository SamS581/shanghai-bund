"""Night candidate: two training-derived luminous cores, warm physically shaded light.
No exact fixture geometry or source photometry claim. Keep prior night sky and other lights.
"""
import bpy,json,numpy as np,time,shutil
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-roadside-night-trial-1925';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera;bpy.context.view_layer.update()
R=json.load(open(J/'signal-roadside-light-tracks-1922/roadside-refined-cores-public.json'));old=[o for o in s.objects if o.type=='LIGHT'];report={'limits':'Two visually reviewed dusk training lamp cores approximate 3D positions; estimated warm point lights and output, not absolute night photometry. Candidate only; no other light or sky changed.','existingLightCount':len(old),'lights':[],'skips':[]}
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(v):return np.array([v.x,v.z,-v.y])
for q in R['groups']:
 if q['status']!='candidate core':continue
 X=np.array(q['XYZ']);C=w(X);nearest=min(((o.location-C).length,o.name)for o in old if o.data.type!='SUN')
 # Actual ground height below the core, to reject an obviously impossible fixture location.
 ok,loc,no,face,ob,mat=s.ray_cast(bpy.context.evaluated_depsgraph_get(),w([X[0],X[1]-.15,X[2]]),Vector((0,0,-1)),distance=25)
 if nearest[0]<2.5:report['skips'].append({'group':q['group'],'nearestExistingLight':nearest,'reason':'possible duplicate'});continue
 if not ok or X[1]-loc.z<1.5 or X[1]-loc.z>13:report['skips'].append({'group':q['group'],'nearestExistingLight':nearest,'groundHit':float(loc.z)if ok else None,'reason':'uncertain fixture height'});continue
 # Source warm intensity is qualitative; light power physically illustrative.
 l=bpy.data.lights.new(f'1925 inferred warm roadside source {q["group"]}',type='POINT');l.energy=360.;l.color=(1.0,.64,.34);l.shadow_soft_size=.22;ob0=bpy.data.objects.new(l.name,l);s.collection.objects.link(ob0);ob0.location=C
 report['lights'].append({'group':q['group'],'XYZ':X.tolist(),'powerWEstimated':l.energy,'color':list(l.color),'radiusM':l.shadow_soft_size,'nearestPriorLight':nearest,'firstSurfaceBelow':ob.name,'surfaceHeightM':float(loc.z),'heightAboveFirstSurfaceM':float(X[1]-loc.z)})
(O/'night-light-trial-public.json').write_text(json.dumps(report,indent=2));assert report['lights'],report
bpy.context.view_layer.update();deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@k).z);C=np.array([xz[0],gy+1.65,xz[1]]);target=C+np.array([.18*25,3.,.98*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*690/1050;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=800;s.render.resolution_y=500;s.render.resolution_percentage=100;s.cycles.samples=24;s.cycles.adaptive_threshold=.14;s.cycles.use_denoising=False
shutil.copy2(J/'signal-historic-mode-sync-1912/night-forward.png',O/'night-baseline.png');s.render.filepath=str(O/'night-candidate.png');now=time.time();bpy.ops.render.render(write_still=True);report['actualRenderSeconds']=time.time()-now;(O/'night-light-trial-public.json').write_text(json.dumps(report,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-roadside-trial-1925.blend'))
