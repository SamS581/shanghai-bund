"""Night dome/drum lighting refinement after recessed fixtures failed to
light the measured upper landmark. Test line of sight from candidate
rooftop-mounted area fixtures to actual shaped surfaces; preserve measured
facade materials, geometry, and daytime. Inferred lights, not a survey."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'modern-west-night-1187';r=json.load(open(p/'hsbc-dome-619/dome-fit-620-private.json'));lan=json.load(open(p/'hsbc-dome-619/lantern-ring-fit-621-private.json'));dr=json.load(open(p/'hsbc-dome-619/drum-corner-fit-640-private.json'));ref=json.load(open(d/'hsbc-warm-1192-public.json'));bake=json.load(open(p/'hsbc-dome-native-622/bake-report-private.json'))['geometry'];C=np.array(r['centerXZ']);Y=float(r['baseY']);radius=float(r['radiusM']);rt=float(r['topRadiusM']);top=float(r['topY']);trim=float(bake['trimBaseY']);col=np.clip(np.asarray(ref['regions']['dome']['normalizedLinearColor'])**.94,.08,1.)
prev=bpy.app.driver_namespace['apply_selected_923'];prev('night');bpy.context.view_layer.update();s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();rows=[];lights=[]
def B(x,z,y):return Vector((float(x),float(-z),float(y)))
def visible(P,T):
 direction=(T-P).normalized();rayLen=(T-P).length;origin=P
 for _ in range(8):
  dist=(T-origin).length
  hit,loc,N,idx,obj,mat=s.ray_cast(deps,origin,direction,distance=dist+2.)
  if not hit:return (False,'none',None)
  if obj.hide_render:
   origin=loc+direction*.03
   if (origin-P).length>rayLen+1:return(False,'hidden only',None)
   continue
  return (obj.name.startswith('landmark 178407325') and (loc-T).length<3.0,obj.name,float((loc-T).length))
 return (False,'too many hits',None)
def install(name,target,center,n,offset,height_candidates,power,size):
 candidates=[]
 for extra in offset:
  for yy in height_candidates:
   P=B(center[0]+n[0]*extra,center[1]+n[1]*extra,yy);ok,obj,miss=visible(P,target);candidates.append((ok,miss if miss is not None else 1e8,P,obj))
 choice=next((q for q in candidates if q[0]),None)
 if choice is None:
  rows.append({'kind':name,'selected':False,'tested':len(candidates),'firstHits':sorted(set(q[-1] for q in candidates))[:8]});return
 _,miss,P,obj=choice;dist=(target-P).length
 L=bpy.data.lights.new('1226 visibility checked '+name,'AREA');L.shape='DISK';L.size=size;L.spread=math.radians(95);L.color=tuple(col);L.energy=0.;o=bpy.data.objects.new('1226 HSBC elevated '+name+' '+str(len(lights)),L);bpy.context.collection.objects.link(o);o.location=P;o.rotation_euler=(target-P).to_track_quat('-Z','Y').to_euler()
 # Preserve approximate illumination at target without relying on reserve colors.
 E=float(power*(dist/9.)**2);E=float(np.clip(E,250,6500));lights.append((L,E));rows.append({'kind':name,'selected':True,'targetDistanceM':dist,'lightEnergyW':E,'firstHit':obj,'hitToTargetM':miss,'tested':len(candidates)})
for a in np.linspace(0,2*np.pi,8,endpoint=False):
 n=np.array([np.cos(a),np.sin(a)]);yy=trim+.57*(top-trim);t=(yy-Y)/(top-Y);rs=math.sqrt(rt*rt+(radius*radius-rt*rt)*(1-t*t));T=B(C[0]+rs*n[0],C[1]+rs*n[1],yy);install('dome cap wash',T,C,n,[radius+11,radius+8,radius+5],[yy+3.5,yy+6.,yy+1.2],1050,5.0)
T0=np.asarray(dr['topCornersWorldM']);B0=np.asarray(dr['bottomCornersWorldM']);cc=np.asarray(dr['centerXZ'])
for i in range(len(T0)):
 j=(i+1)%len(T0);v=(T0[i]+T0[j]+B0[i]+B0[j])/4.;n=v[[0,2]]-cc;n/=np.linalg.norm(n);ra=np.linalg.norm(v[[0,2]]-cc);T=B(v[0],v[2],v[1]);install('drum facade wash',T,cc,n,[ra+11,ra+8,ra+5],[v[1]+3.,v[1]+5.,v[1]+.6],1375,6.0)
rc=np.asarray(lan['centerXZ']);ry=float(lan['ringHeightM']);rr=float(lan['ringRadiusM'])
for a in np.linspace(0,2*np.pi,4,endpoint=False):
 n=np.array([np.cos(a),np.sin(a)]);T=B(rc[0]+2.35*n[0],rc[1]+2.35*n[1],ry-.5);install('lantern relief',T,rc,n,[rr+6,rr+4],[ry+2.,ry+4.,ry-.2],265,2.0)
def mode(m):
 prev(m)
 for L,E in lights:L.energy=E if m=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'hsbc-balanced-wash-1226-public.json').write_text(json.dumps({'testedFixtureGroups':len(rows),'selectedFixtures':len(lights),'rows':rows,'limits':'Broader longer-distance fixture wash, reduced cap/lantern power and softened drum wash based on separate training color/brightness and prior renderer clipping; no heldout color values used. Ray test only, no photometric calibration. Source warm color, same measured geometry/material. Independent actual render needed.'},indent=2));print('1226 valid fixtures',len(lights),'of',len(rows),flush=True)
