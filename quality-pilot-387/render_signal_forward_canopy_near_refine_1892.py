"""Reduce inferred near crown extent to training hull's local upper percentiles, keeping roots fixed.
Compare remaining near gap against three reserved views; no held-out optimization of crown position."""
import bpy,numpy as np,json,time,shutil
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-forward-source-1868';B=J/'signal-forward-canopy-near-render-1890';O=J/'signal-forward-canopy-near-refined-1892';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera;cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
r=json.load(open(B/'canopy-render-public.json'));z=np.load(J/'signal-forward-canopy-near-plan-1888/canopy-visual-hull-private.npz');P=z['P'][z['keep']]
def w(q):return Vector((q[0],-q[2],q[1]))
rep={'limits':'Three near tree roots fixed; reduce height to local training visual hull 92nd percentile +0.3m and narrow broad inferred crowns. Evaluated against reserved photos not used in fitting.','reserves':[74,78,82],'cropXYXY':[465,125,1100,585],'placements':[],'views':[]}
for i,q in enumerate(r['placements']):
 root=np.array(q['rootXZ']);gy=q['rootY'];s0=P[np.linalg.norm(P[:,[0,2]]-root,axis=1)<3.8];top=float(np.percentile(s0[:,1],92)+.30);zscale=(top-gy)/(q['topWorldY']-gy);xy=[.95,.92,.86][i];rootW=w([root[0],gy,root[1]]);M=Matrix.Translation(rootW)@Matrix.Diagonal((xy,xy,zscale,1))@Matrix.Translation(-rootW)
 for name in q['objects']:
  ob=bpy.data.objects[name];ob.matrix_world=M@ob.matrix_world
 rep['placements'].append({**q,'previousTopY':q['topWorldY'],'refinedTopY':top,'scaleFactors':[xy,xy,zscale],'newScaleXYZ':[q['scaleXYZ'][0]*xy,q['scaleXYZ'][1]*xy,q['scaleXYZ'][2]*zscale]})
bpy.context.view_layer.update();s.cycles.samples=20;s.cycles.adaptive_threshold=.13;s.cycles.use_denoising=False;s.render.resolution_percentage=100
for i in rep['reserves']:
 shutil.copy2(J/'signal-forward-canopy-render-1884'/f'{i}-candidate.png',O/f'{i}-baseline.png');q=cams[i];W,H=q['W'],q['H'];c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*q['F']/W;c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=rep['cropXYXY'];s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H;s.render.filepath=str(O/f'{i}-candidate.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'seconds':time.time()-t})
(O/'canopy-refinement-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-near-canopy-refined-1892.blend'))
