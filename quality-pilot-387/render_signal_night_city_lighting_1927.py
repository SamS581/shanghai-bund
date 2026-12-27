"""Scene-wide night appearance trial; direct physical lamps using existing geometry.
Approximate urban light design informed by six nearby source photographs, not surveyed
luminaire placements or photometry. All world geometry and existing night textures unchanged.
"""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-city-lighting-1927';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck']
def w(p):return Vector((p[0],-p[2],p[1]))
def eye(x,z):
 iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([x,12,z]),iv.to_3x3()@Vector((0,0,-1)),distance=40)
 assert ok,(x,z)
 return np.array([x,float((deck.matrix_world@k).z)+1.65,z])
views=[('south',eye(240,582.3),(.18,0,.98)),('north',eye(242.3,586.7),(-.57,0,-.82)),('west',eye(240,582.3),(-.87,.13,.49))]
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;s.render.resolution_percentage=100;s.cycles.samples=32;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.09
c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*620/1050;c.data.shift_x=c.data.shift_y=0
report={'limits':'Nearby night images indicate warmly floodlit masonry, localized pools from white mast lights and urban sky haze. Not same viewpoints; no exact photometric or fixture placement claim. No geometry changes. Trial only. Before/after same camera and raw render settings (Blender build lacks OpenImageDenoise).','views':[],'newLights':[]}
def render(tag):
 for label,C,d in views:
  c.location=w(C);c.rotation_euler=(w(C+30*np.array(d))-c.location).to_track_quat('-Z','Y').to_euler()
  s.render.filepath=str(O/f'{tag}-{label}.png');t=time.time();bpy.ops.render.render(write_still=True)
  report['views'].append({'candidate':tag,'label':label,'eyeXYZ':C.tolist(),'direction':list(d),'seconds':time.time()-t})
  (O/'night-city-lighting-public.json').write_text(json.dumps(report,indent=2))
render('baseline')
col=bpy.data.collections.new('1927 source-inspired physical city night illumination');s.collection.children.link(col)
def spot(name,p,t,power,colour,spread,radius):
 l=bpy.data.lights.new(name,'SPOT');l.energy=power;l.color=colour;l.spot_size=np.radians(spread);l.spot_blend=.7;l.shadow_soft_size=radius
 o=bpy.data.objects.new(name,l);col.objects.link(o);o.location=w(p);o.rotation_euler=(w(t)-o.location).to_track_quat('-Z','Y').to_euler()
 report['newLights'].append({'name':name,'locationXYZ':list(p),'targetXYZ':list(t),'estimatedWatts':power,'colour':list(colour),'coneDegrees':spread,'softRadiusM':radius})
# Near physical masonry: actual visible building bounds from mesh audit, not surveyed luminaires.
# Moderately warm light aimed at existing vertical surfaces from lower facade terrace level,
# with broad cones and overlapping fades rather than an emissive flat photo.
for j,(p,t) in enumerate([
 ((241,0,651),(229,22,668)),((226,0,642),(217,25,659)),
 ((254,4,668),(246,27,686)),((269,5,678),(259,31,702)),
 ((190,-1,606),(168,14,618)),((180,-1,582),(157,12,592)),
 ((148,-.8,544),(130,11,553)),((161,-.8,565),(144,12,574)),
 ]):spot('1927 inferred warm architecture wash %02d'%j,p,t,9000,(1,.66,.34),47,1.0)
# The existing rail/mast lights retain measured locations. Increase only white mast contribution
# to create stronger local pool contrast like the nearby actual night images. 
for o in s.objects:
 if o.type=='LIGHT' and o.name.startswith('1807 bounded visual mast illumination'):
  old=o.data.energy;o.data.energy=old*2.35;o.data.color=(1,.93,.81)
  report.setdefault('adjustedMasts',[]).append({'name':o.name,'oldW':old,'newW':o.data.energy,'color':list(o.data.color)})
# Two previously validated, nonduplicate luminous core locations, same conservative point powers.
for q in json.load(open(J/'signal-roadside-night-trial-1925/night-light-trial-public.json'))['lights']:
 l=bpy.data.lights.new('1927 inferred warm source core '+str(q['group']),'POINT');l.energy=q['powerWEstimated'];l.color=q['color'];l.shadow_soft_size=q['radiusM']
 o=bpy.data.objects.new(l.name,l);col.objects.link(o);o.location=w(q['XYZ'])
 report['newLights'].append({'name':o.name,'locationXYZ':q['XYZ'],'estimatedWatts':l.energy,'colour':list(l.color)})
bpy.context.view_layer.update()
render('candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-city-lighting-trial-1927.blend'))
