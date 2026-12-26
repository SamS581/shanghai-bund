"""Raster current physical 3D skyline in each old calibrated day
camera. Use real source alpha and current nearest-depth gate. Two new
held-out color views never feed the new selected shader.
"""
from pathlib import Path
import numpy as np,json,subprocess
from PIL import Image
from scipy.ndimage import distance_transform_edt,binary_erosion
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-native-day-1706';exe='/tmp/raster-night-current-1695'
subprocess.run(['g++','-O3','-std=c++17',str(J.parent/'raster_night_current_1695.cpp'),'-o',exe],check=True)
T=np.load(J/'signal-native-night-1695/current-skyline-night-triangles-private.npz')['T'];d=json.load(open(O/'day-source-camera-private.json'));train=['north-day-0','north-day-2','north-day-4','day-2-color','commons165'];reserve=['north-day-1','north-day-3','north-day-5','day-north-color'];rows=[]
for q in d['rows']:
 name=q['name']
 if name not in train+reserve:continue
 W,H=q['W'],q['H'];sc=min(1,1024/max(W,H));w,h=round(W*sc),round(H*sc);basis=np.stack([q['rightBlender'],q['downBlender'],q['forwardBlender']],axis=1);C=np.array(q['centerBlender']);Q=(T-C)@basis
 a=O/(name+'-current-tris-private.f32');b=O/(name+'-current-depth-private.f32');Q.astype('<f4').tofile(a)
 fx,fy,cx,cy=q['fx']*w/W,q['fy']*h/H,q['cx']*w/W,q['cy']*h/H
 subprocess.run([exe,str(a),str(b),str(w),str(h),str(fx),str(fy),str(cx),str(cy)],check=True)
 dep=np.fromfile(b,'<f4').reshape(h,w);ok=np.isfinite(dep);img=np.asarray(Image.open(O/(name+'-source-private.png')).convert('RGBA').resize((w,h),Image.Resampling.LANCZOS));alpha=img[:,:,3]>127
 # Depth discontinuities near physical silhouette and large adjacent
 # geometry edges receive conservative erosion; no texture fill outside mask.
 support=alpha&ok;dst=np.uint16(np.where(ok,np.clip(dep,0,4095.9)*65535/4096,65535));Image.fromarray(dst).save(O/(name+'-current-depth-private.png'))
 conservative=distance_transform_edt(support);g=np.clip((conservative-1.)/2.5,0,1);mask=np.asarray(Image.open(O/(name+'-source-private.png')).convert('RGBA'));a2=np.asarray(Image.fromarray(np.uint8(g*255+.5)).resize((W,H),Image.Resampling.BILINEAR));mask=mask.copy();mask[:,:,3]=np.minimum(mask[:,:,3],a2);Image.fromarray(mask).save(O/(name+'-new-gated-private.png'))
 rows.append({**q,'depthW':w,'depthH':h,'currentModelDepthPixels':int(ok.sum()),'sourceAlphaPixels':int(alpha.sum()),'overlapPixels':int(support.sum()),'strongConservativePixels':int((g>.5).sum()),'role':'train'if name in train else 'reserve'})
 a.unlink();b.unlink()
r={'train':train,'reserve':reserve,'rows':rows,'depthNormalizationM':4096,'limits':'New model visibility raster with calibrated day source cameras. No old depth map reused. Inexact mapped 3D scene silhouettes remain; conservative alpha rejects gaps and physical depth occlusion. Actual day illumination/exposure differs across captures.'};(O/'day-current-depth-public.json').write_text(json.dumps({**r,'rows':[{k:v for k,v in q.items() if k not in ['centerBlender','rightBlender','downBlender','forwardBlender']}for q in rows]},indent=2));(O/'day-current-depth-private.json').write_text(json.dumps(r,indent=2));print([(q['name'],q['role'],q['overlapPixels'],q['strongConservativePixels'])for q in rows])
