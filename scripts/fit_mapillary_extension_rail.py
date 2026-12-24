"""Measure a provisional local river-side rail line using training stereo.
Sparse, semantic fence pixels need corroboration from distinct cameras.
Unobserved intervals use an explicitly approximate path-parallel offset.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import median_abs_deviation
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('ground',type=Path);p.add_argument('out',type=Path);p.add_argument('--figure',type=Path);a=p.parse_args()
poses=[q for q in json.load(open(a.prepared/'poses.json'))['poses'] if q['role']=='train'];track=np.array(sorted([q['cameraLocalM'] for q in poses],key=lambda q:q[2]));g=json.load(open(a.ground));A,B,C=g['planeYXZ'];P=[];S=[];L=[]
for i,q in enumerate(poses):
 d=np.load(a.fine/(q['id']+'-fine.npz'));x,y,z=np.moveaxis(d['world'],-1,0);h=y-(A*x+B*z+C);cx=np.interp(z,track[:,2],track[:,0])
 m=d['valid']&np.isin(d['lab'],[3,4,5])&(x-cx>2.7)&(x-cx<13)&(h>.25)&(h<1.9)&(z>12)&(z<110)
 P.append(np.stack([x[m],z[m],h[m],x[m]-cx[m]],axis=1));S.append(np.full(m.sum(),i));L.append(d['lab'][m])
P=np.concatenate(P);S=np.concatenate(S);L=np.concatenate(L);rows=[]
for z in np.arange(16,111,8):
 m=(abs(P[:,1]-z)<6)&(L==4);r=P[m];s=S[m]
 # Median per source prevents a single panorama from dominating.
 v=np.array([np.median(r[s==k,3]) for k in np.unique(s) if (s==k).sum()>=3])
 if len(v)>=3 and len(r)>=24:
    off=float(np.median(v));mad=float(median_abs_deviation(v,scale='normal'))
    if mad<1.4 and 3.2<=off<=10.5:
        rows.append({'zM':float(z),'offsetM':off,'sourceViews':len(v),'fenceSamples':len(r),'sourceMedianMAD':mad,'measured':True});continue
 rows.append({'zM':float(z),'offsetM':None,'sourceViews':len(v),'fenceSamples':len(r),'measured':False})
accepted=[r for r in rows if r['measured']]
# Existing 127 m approximate edge at z=12 matches measured fence around 0-5m.
oldOffset=11.8+(12+64)*.045-np.interp(12,track[:,2],track[:,0])
measuredZ=[12]+[q['zM'] for q in accepted];measuredO=[float(oldOffset)]+[q['offsetM'] for q in accepted]
for r in rows:
 if not r['measured']:r['offsetM']=float(np.interp(r['zM'],measuredZ,measuredO))
 # Avoid extreme jumps from a few sparse points, preserving clearance.
 r['offsetM']=float(np.clip(r['offsetM'],3.5,10.5))
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; direct stereo fence pixels only','samples':len(P),'fenceSamples':int((L==4).sum()),'observedBins':len(accepted),'nodes':[{'zM':12.,'offsetM':float(oldOffset),'measured':False}]+rows,'limits':'Source-balanced estimate, not survey; unobserved bins interpolated, no claim of exact fence position. Offset from center of training camera track, no road surface inference.'}
a.out.write_text(json.dumps(report,indent=2)+'\n');print(report)
if a.figure:
 im=Image.new('RGB',(1240,440),'#f8fafc');d=ImageDraw.Draw(im);d.text((20,10),'River-side fence evidence relative to the captured walking path',fill='#0f172a')
 def pt(z,o):return (70+(z-10)*11,370-(o-2)*31)
 for z in range(10,111,10):
    u,_=pt(z,2);d.line((u,46,u,370),fill='#cbd5e1');d.text((u-12,380),str(z)+' m',fill='#334155')
 for x,z,h,o in P[L==4]:
    u,v=pt(z,o);d.point((u,v),fill='#64748b')
 d.line([pt(q['zM'],q['offsetM']) for q in report['nodes']],fill='#2563eb',width=3)
 for r in accepted:
    u,v=pt(r['zM'],r['offsetM']);d.ellipse((u-5,v-5,u+5,v+5),fill='#dc2626')
 d.text((70,412),'Red: corroborated fence-bin estimate. Blue: provisional rail path. Gray: measured semantic fence samples.',fill='#0f172a')
 im.save(a.figure)
