"""Estimated physical dome/lantern floodlighting on actual reconstructed
HSBC landmark geometry. 2026 training source #3 gives warm color, prior
623 measured dome and lantern anchor positions determine scale. No source
projection on HSBC required, no measured fixture layout/power claim."""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'modern-west-night-1187';r=json.load(open(p/'hsbc-dome-619/dome-fit-620-private.json'));lan=json.load(open(p/'hsbc-dome-619/lantern-ring-fit-621-private.json'));ref=json.load(open(d/'hsbc-warm-1192-public.json'));C=np.array(r['centerXZ']);Y=float(r['baseY']);radius=float(r['radiusM']);col=np.clip(np.asarray(ref['regions']['dome']['normalizedLinearColor'])**.82,.1,1.);lights=[];rows=[]
def make(P,T,power,size,kind):
 L=bpy.data.lights.new('1206 HSBC estimated '+kind,'AREA');L.shape='DISK';L.size=size;L.spread=math.radians(75);L.color=tuple(col);L.energy=0.;o=bpy.data.objects.new('1206 HSBC dome wash '+str(len(lights)),L);bpy.context.collection.objects.link(o);o.location=P;o.rotation_euler=(T-P).to_track_quat('-Z','Y').to_euler();lights.append((L,power));rows.append({'kind':kind,'estimatedPowerW':power,'locationBlenderM':list(P),'targetBlenderM':list(T)})
for a in np.linspace(0,2*np.pi,8,endpoint=False):
 n=np.array([np.cos(a),np.sin(a)]);P=Vector((C[0]+(radius+.9)*n[0],-(C[1]+(radius+.9)*n[1]),Y+.2));T=Vector((C[0]+radius*.52*n[0],-(C[1]+radius*.52*n[1]),Y+5.6));make(P,T,950,1.4,'elevated dome wash')
c=np.array(lan['centerXZ']);y=float(lan['ringHeightM']);rr=float(lan['ringRadiusM'])
for a in np.linspace(0,2*np.pi,4,endpoint=False):
 n=np.array([np.cos(a),np.sin(a)]);P=Vector((c[0]+(rr+.75)*n[0],-(c[1]+(rr+.75)*n[1]),y-.9));T=Vector((c[0]+rr*.5*n[0],-(c[1]+rr*.5*n[1]),y+1.6));make(P,T,160,.65,'lantern wash')
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 for L,power in lights:L.energy=power if m=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'dome-physical-1206-public.json').write_text(json.dumps({'lights':rows,'colorLinear':col.tolist(),'limits':'Measured dome geometry anchor and observed training-source warm stone color, inferred symmetric area-light layout and energy. Night only, no HSBC photo projection. Independent actual test required.'},indent=2));print('1206 dome lights',len(rows),flush=True)
