"""Bound rounded shrub candidates to independently supported low vegetation
at the measured west border. Fit local position and elevation to actual
cell evidence; round shrub forms are analogues, not individual leaf scans.
"""
import json,numpy as np
from pathlib import Path
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');d=p/'central-garden-737';D=np.load(d/'low-vegetation-737-private.npz');R=D['cellRecords'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);m=json.load(open('release382/Full-scene/scene-manifest.json'));B=m['westBorder']['nodes'];bz=np.array([q['zM'] for q in B]);bo=np.array([q['smoothOffsetM'] for q in B]);bh=np.array([q['smoothTopHeightM'] for q in B])
def ground(x,z):
 a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];v=np.clip((z-lo)/(hi-lo),0,1);t=v*v*(3-2*v);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def border(z):return np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo)
sel=(abs(R[:,0]-border(R[:,2]))<2.0)&(R[:,6]>=3)&(R[:,2]>-35)&(R[:,2]<140)
A=R[sel];step=.25;zz=np.arange(-35,140,step);hist=np.histogram(A[:,2],bins=np.r_[zz,zz[-1]+step],weights=np.minimum(A[:,6],8))[0];smooth=gaussian_filter1d(hist.astype(float),1.4);idx,_=find_peaks(smooth,distance=int(1.65/step),prominence=2.5,height=3.8)
rows=[]
for j in idx:
 z0=zz[j]+step/2;v=A[abs(A[:,2]-z0)<.95]
 if len(v)<6:continue
 x=float(np.median(v[:,0]));z=float(np.median(v[:,2]));y=float(np.percentile(v[:,8],85));g=float(ground(x,z));h=float(np.clip(y-g+.35,.55,1.35));radius=float(np.clip(np.percentile(abs(v[:,2]-z),85)+.25,.48,.90))
 # Vegetation lies behind measured border and outside playable envelope.
 x=min(x,float(border(z)-.18));ybase=y-h
 if x+radius>np.interp(z,E[:,0],E[:,1])-3.5:continue
 rows.append({'centerXZ':[x,z],'bottomY':ybase,'topY':y,'radiusM':radius,'heightM':h,'supportCells':len(v),'medianIndependentCameras':float(np.median(v[:,6])),'observedMedianRGB':np.median(v[:,3:6],axis=0).tolist()})
rep={'candidateShrubCenters':len(rows),'supportedBorderCells':len(A),'rows':rows,'limits':'Measured low vegetation cell locations and observed top heights; round planted forms are inferred within conservative envelopes. Gaps not reconstructed, no actual plant species claim. Additional trial must be evaluated at independent walking positions.'}
(d/'topiary-740-private.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='rows'},flush=True);print([(round(q['centerXZ'][1],1),q['supportCells']) for q in rows])
