"""Night-only physical warm floodlight candidate on measured HSBC facade.
Training photo 2026 wide #3 supplies color direction not actual watts or
fixture pose. Lights illuminate true 3D limestone relief and windows,
not an emissive photo overlay; keep day/dusk untouched. Independently
test against modern whole-photo and translated walkway renders."""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'modern-west-night-1187';r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));ref=json.load(open(d/'hsbc-warm-1192-public.json'));C=np.array(r['centerXZ']);ang=np.deg2rad(r['eastNormalAngleDeg']);E=Vector((np.cos(ang),-np.sin(ang),0));N=Vector((np.sin(ang),-np.cos(ang),0));O=Vector((C[0],-C[1],0))
# Correct north-oriented tangent sign: E and N in Blender XY, N chosen
# to point in positive geographic z (negative Blender y).
N=Vector((-np.sin(ang),-np.cos(ang),0));assert abs(E.dot(N))<1e-6
baseColor=np.array(ref['regions']['upperFacade']['normalizedLinearColor']);# stone reflectance warm; use less saturated light than actual photographed surface
colorExp=float(os.getenv('BUND_HSBC_FLOOD_COLOR_EXP','0.58'));color=np.clip(baseColor**colorExp,.12,1);power=float(os.getenv('BUND_HSBC_FLOOD_POWER','1.0'));power=np.clip(power,.25,2.5)
rows=[];lamps=[]
def place(kind,t,e,y,te,ty,watts,width,spread):
 loc=O+N*t+E*e+Vector((0,0,y));target=O+N*t+E*te+Vector((0,0,ty));L=bpy.data.lights.new('1193 HSBC inferred '+kind,'AREA');L.shape='RECTANGLE';L.size=width;L.size_y=1.0;L.energy=0.;L.color=tuple(color);L.spread=math.radians(spread);ob=bpy.data.objects.new('1193 HSBC inferred '+kind+' '+str(len(rows)),L);bpy.context.collection.objects.link(ob);ob.location=loc;ob.rotation_euler=(target-loc).to_track_quat('-Z','Y').to_euler();lamps.append((L,watts*power));rows.append({'kind':kind,'alongFacadeM':float(t),'fixtureHeightM':float(y),'targetHeightM':float(ty),'estimatedPowerW':float(watts*power),'sizeM':float(width),'spreadDeg':spread})
for t in np.arange(-37.5,38,7.5):place('base upward stone wash',float(t),5.2,-.8,.4,10.8,7200,4.5,79)
for t in np.arange(-37.5,38,12.5):place('cornice relief wash',float(t),3.1,16.7,.4,23.3,3000,5.5,84)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 for L,w in lamps:L.energy=w if m=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-hsbc-warm-1193-public.json').write_text(json.dumps({'lights':rows,'colorLinear':color.tolist(),'powerMultiplier':float(power),'colorExponent':colorExp,'limits':'Plausible physically shaded fixture layout aligned to measured facade axes. Unknown actual luminaire positions/optics/power; inferred from real warm training source. Independent appearance validation required; night only.'},indent=2));print('1193 area fixtures',len(rows),flush=True)
