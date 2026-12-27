"""Correct protruding generic crown underside and connect the measured shaft to the stone podium.
Physical lower glass crown, preserving surveyed spire and high stepped roof.
"""
import bpy,bmesh,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-guangming-shaft-1778';D=J/'signal-south-guangming-1768';O=J/'signal-guangming-crown-1791';O.mkdir(exist_ok=True);fit=json.load(open(A/'shaft-outline-public.json'));P=np.array(fit['footprintXZ']);center=P.mean(0);s=bpy.context.scene;c=s.camera;ob=bpy.data.objects['1651 Bright source-consistent physical crown'];cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};crop=[390,130,710,755];res=[62,69,70]
rep={'limits':'Replace lower generic overhanging crown and make a physical transition to existing upper roof and podium. Glass crown profile approximated from source silhouettes, spire and upper stepped roof preserved. No new exact roof survey. Separate physical and training texture variants preserved for comparison.','localReserves':res,'cropXYXY':crop,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=28;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'crown-render-public.json').write_text(json.dumps(rep,indent=2))
# Existing 1788 corrected shaft and visible atlas. Remove atlas temporarily for physical-only validation.
atl=[x for x in bpy.data.objects if x.name.startswith('1788 fixed corroborated shaft appearance')];assert len(atl)==3
for x in atl:x.hide_render=True
for i in [62,69]:
 if not (O/(str(i)+'-previous-physical.png')).exists():look(i);render(str(i)+'-previous-physical')
 else:rep['actualViews'].append({'label':str(i)+'-previous-physical','reusedExact1788':True})
# Remove lower crown panels and huge underside horizontal cap(s), not any roof >119.0 or unchanged spire.
bm=bmesh.new();bm.from_mesh(ob.data);inv=ob.matrix_world.inverted()
def world(v):
 q=ob.matrix_world@v.co;return np.array([q.x,q.z,-q.y])
kill=[]
for f in bm.faces:
 q=np.array([world(v)for v in f.verts]);mn,mx=q[:,1].min(),q[:,1].max()
 if mn>=100.20 and mx<=119.01:kill.append(f)
 # Some remaining old slab faces at the shaft base are wholly horizontal and extend outside new body; retain full podium roof itself.
assert len(kill)>20,len(kill);rep['removedLowerCrownFaces']=len(kill);bmesh.ops.delete(bm,geom=kill,context='FACES_ONLY');bm.to_mesh(ob.data);bm.free();ob.data.update()
# Build new ring profile with corner glass rising into stepped roof; visual physical geometry.
def mat(name,rgb,rough,metal=0):
 m=bpy.data.materials.new('1791 '+name);m.use_nodes=True;b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
mats=[bpy.data.materials['1788 pale limestone shaft'],bpy.data.materials['1788 cut stone window jamb'],mat('muted blue reflective crown glass',[.12,.20,.25],.28,.15),mat('dark crown mullions',[.055,.07,.08],.45,.3),mat('weathered blue steel roof transition',[.16,.21,.22],.56,.25)]
V=[];F=[];M=[]
def quad(q,m):
 i=len(V);V.extend([list(x)for x in q]);F.append([i,i+1,i+2,i+3]);M.append(m)
def v(xz,y):return np.array([xz[0],y,xz[1]])
def ring(p,q,y0,y1,m):
 for i in range(len(p)):
  j=(i+1)%len(p);quad([v(p[i],y0),v(p[j],y0),v(q[j],y1),v(q[i],y1)],m)
# The measured shaft stands on a continuous stone cornice, not unrooted.
lower=center+(P-center)*1.025;ring(lower,lower,22.9,24.5,0);ring(lower,P,24.5,25.08,1)
# Glass facade rises in a tapered stepped profile. Concentrate realistic vertical divisions.
low=center+(P-center)*.985;mid=center+(P-center)*.97;upper=center+(P-center)*.78
ring(P,low,100.35,100.8,1);ring(low,mid,100.8,110.5,2);ring(mid,upper,110.5,119.05,4)
# Visible blue glass panel divisions along stable six sides.
sg=np.sign(np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1)))
for i in range(len(P)):
 j=(i+1)%len(P);ed=low[j]-low[i];L=np.linalg.norm(ed);normal=sg*np.array([ed[1],-ed[0]])/L;count=max(2,round(L/1.6))
 for k in range(count+1):
  u=k/count;p0=low[i]*(1-u)+low[j]*u+normal*.035;p1=mid[i]*(1-u)+mid[j]*u+normal*.035;e=ed/L*.045
  quad([v(p0-e,100.82),v(p0+e,100.82),v(p1+e,110.48),v(p1-e,110.48)],3)
 for yy in [103.9,107.2,110.45]:
  t=np.clip((yy-100.8)/(110.5-100.8),0,1);a=low[i]*(1-t)+mid[i]*t+normal*.04;b=low[j]*(1-t)+mid[j]*t+normal*.04;quad([v(a,yy),v(b,yy),v(b,yy+.07),v(a,yy+.07)],3)
me=bpy.data.meshes.new('1791 connected crown and podium cap');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for p,m in zip(me.polygons,M):p.material_index=m
o=bpy.data.objects.new(me.name,me);s.collection.objects.link(o);rep['newTransitionFaces']=len(F)
for i in res:look(i);render(str(i)+'-physical')
for x in atl:x.hide_render=False
for i in [62,69]:look(i);render(str(i)+'-atlas')
look(73,False);s.render.resolution_x=900;s.render.resolution_y=818;render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-corrected-crown-1791.blend'))
