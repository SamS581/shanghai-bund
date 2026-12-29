"""Pre-render native solid ground/overlap checks for the only source-qualified
low-context roof and upper facade. If existing land closure and occluders
are missing, do not create an unsupported exposed lower building."""
import bpy,numpy as np,json,re,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=R.parents[1]
def audit():
 fit=json.load(open(R/'original-corridor-middle-low-context-roof-fit-private.json'));tex=json.load(open(R/'original-corridor-middle-low-context-texture-prep-private.json'));Q=[q for q in fit if q['passHeldoutRoof']];assert len(Q)==1 and len(tex)==1 and tex[0]['passAnySourceTexture'] and Q[0]['name']==tex[0]['name'];q=Q[0]
 # Exact qualified distant context and water plane; no source-rejected tower,
 # ripple or ribbon. Keep all previous real occluders.
 for o in bpy.context.scene.objects:
  if o.name.startswith('2004 sixth scenic far skyline supported ribbons'):o.hide_render=True
 for file in ('build_signal_original_corridor_middle_tower_faces_2004.py','build_signal_original_corridor_middle_left_pair_solid_2004.py','build_signal_original_corridor_source_water_datum_2004.py','build_signal_original_corridor_farbank_stone_footing_2004.py'):
  f=runpy.run_path(str(root/file))['build'];f(True)if ('source_water_datum' in file or 'farbank_stone_footing' in file)else f()
 s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);P=np.asarray(q['roofCornersSourceWorld'])@B.T;center=P.mean(0);ground=[];isground=re.compile(r'(?i)(terrain|ground|land|bank|earth|mapped.*surface)')
 # Test actual scene land below exact approximate footprint. Vertical depth
 # through multiple surfaces; no fake plane if native ground absent.
 for p in np.vstack((center,P)):
  h=Vector((p[0],p[1],float(p[2])+5));hits=[]
  for k in range(8):
   hhit,loc,no,ix,o,M=s.ray_cast(dep,h,Vector((0,0,-1)),distance=max(.01,h.z+35))
   if not hhit:break
   hits.append(dict(name=o.name,z=float(loc.z),groundClass=bool(isground.search(o.name)),waterClass='water' in o.name.lower()))
   if loc.z<-34:break
   h=loc+Vector((0,0,-.04))
  ground.append(hits)
 viable=[[a for a in hh if a['groundClass']and not a['waterClass']and -7.0<a['z']<20.]for hh in ground];groundOK=all(viable)
 groundZ=float(np.median([v[0]['z']for v in viable if v]))if groundOK else None
 # Native prior upper overlap and lower-source occlusion. Existing work
 # cannot be "fixed" by exposing a fictitious tower base; exact source
 # photographs confirm upper facade only.
 C={q['row']:q for q in json.load(open(R/'original-corridor-middle-low-context-holdout-cameras-private.json'))};face=next(f for f in tex[0]['faces']if f['passHeldoutTexture']);j=face['face'];a=P[j];b=P[(j+1)%4];probes=[]
 for i in [k['row']for k in q['heldout']]:
  O=Vector(B@np.asarray(C[i]['cameraLocalM']))
  for h0 in (18.,42.,58.,83.,115.,145.,170.):
   for u in (.18,.50,.82):
    target=Vector((1-u)*a+u*b-np.array([0,0,h0]));d=target-O;dist=d.length;d.normalize();hit,loc,no,ix,obj,M=s.ray_cast(dep,O,d,distance=dist+20);delta=float((loc-O).length-dist)if hit else None
    kind='missing' if not hit else 'occluded' if delta<-2. else 'duplicate' if delta<2. else 'behind'
    probes.append(dict(row=i,belowRoofM=h0,u=u,kind=kind,name=obj.name if hit else None,distanceDeltaM=delta))
 upper=[p for p in probes if p['belowRoofM']<=63.];lower=[p for p in probes if p['belowRoofM']>63.];new=float(sum(p['kind']in ('missing','behind')for p in upper)/len(upper));dup=float(sum(p['kind']=='duplicate'for p in upper)/len(upper));occluded=float(sum(p['kind']=='occluded'and p['name'] and not any(k in p['name'].lower()for k in ('water','sky','ribbon')) for p in lower)/len(lower))
 gate=bool(groundOK and new>=.30 and dup<=.25 and occluded>=.80)
 rec=dict(qualifiedTarget=q['name'],priorLandGroundSupport=ground,groundClosureGate=groundOK,groundZM=groundZ,upperNewSurfaceFraction=new,upperNearDuplicateFraction=dup,lowerPhysicallyOccludedFraction=occluded,passNativeGroundAndDepth=gate,probes=probes,limits='Ground must be supported by actual prior native land at all footprint corners/center; upper visible source facade and lower exposed inferred mass audited separately. No arbitrary ground plane or fake exposed lower building; no render if gate fails.')
 (R/'original-corridor-middle-low-context-native-ground-audit-private.json').write_text(json.dumps(rec,indent=2));return rec
if __name__=='__main__':
 q=audit();print({k:v for k,v in q.items()if k!='probes'},flush=True)
