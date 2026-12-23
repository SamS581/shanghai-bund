"""Single-panorama depth study (not multi-view or surveyed reconstruction).
Usage: python scripts/reconstruct_panorama_depth.py PANORAMA.jpg MODEL.onnx
Dependencies: numpy, Pillow, opencv-python-headless, scipy, onnxruntime.
"""
import hashlib, json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2,onnxruntime as ort
from scipy.optimize import least_squares

src,model=map(Path,sys.argv[1:3]);im=Image.open(src).convert('RGB')
rgb=np.asarray(im.resize((4096,2048),Image.Resampling.LANCZOS))
W,H=1024,512
N=518; f=(N/2)/np.tan(np.radians(52.5));eye=1.65
def unit(theta,phi):
 return np.stack((np.cos(phi)*np.cos(theta),np.sin(phi),np.cos(phi)*np.sin(theta)),axis=-1)
u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H)
theta=u*2*np.pi;phi=(.5-v)*np.pi
rays=unit(theta,phi)
xy=(np.arange(N)+.5-N/2)/f;xx,yy=np.meshgrid(xy,-xy)
opts=ort.SessionOptions();opts.intra_op_num_threads=5
sess=ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
num=np.zeros((H,W));den=np.zeros((H,W));stats=[]
for j in range(8):
 heading=j*np.pi/4;pitch=-np.radians(12)
 front=unit(np.array(heading),np.array(pitch));right=np.array([-np.sin(heading),0,np.cos(heading)]);up=np.cross(right,front)
 face=front+xx[...,None]*right+yy[...,None]*up
 face/=np.linalg.norm(face,axis=-1,keepdims=True)
 theta0=np.arctan2(face[:,:,2],face[:,:,0])%(2*np.pi);phi0=np.arcsin(face[:,:,1])
 uvx=(theta0/(2*np.pi)*rgb.shape[1]-.5).astype('float32')
 uvy=((.5-phi0/np.pi)*rgb.shape[0]-.5).astype('float32')
 pic=cv2.remap(rgb,uvx,uvy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 inp=((pic.astype('float32')/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)[None]
 pred=sess.run(None,{'pixel_values':inp})[0][0]
 dot=face@front
 # Ground is visible in this specific source below -35 degrees. Fit camera-z
 # disparity rather than radial depth; reject outliers and use only lower image.
 valid=(phi0<np.radians(-35))&(phi0>np.radians(-65))&(np.abs(xx)<.8)
 target=(-face[:,:,1]/eye/dot)[valid];p=pred[valid]
 p=p[::4];target=target[::4]
 a0,b0=np.polyfit(p,target,1)
 fit=least_squares(lambda ab:ab[0]*p+ab[1]-target,[max(a0,1e-4),b0],bounds=([1e-7,-np.inf],[np.inf,np.inf]),loss='soft_l1',f_scale=.035)
 a,b=fit.x
 forward=rays@front
 px=(rays@right/np.maximum(forward,.001)*f+N/2-.5)
 py=(-rays@up/np.maximum(forward,.001)*f+N/2-.5)
 valid=(forward>0)&(px>=0)&(px<N-1)&(py>=0)&(py<N-1)
 warped=cv2.remap(pred,px.astype('float32'),py.astype('float32'),cv2.INTER_LINEAR)
 inv=np.clip((a*warped+b)*forward,1/2000,1/.35)
 weight=np.where(valid,np.maximum(0,1-np.maximum(abs(px-N/2),abs(py-N/2))/(N/2))**1.5,0)
 num+=weight*inv;den+=weight
 err=np.median(abs(a*p+b-target));stats.append(dict(heading=j*45,scale=float(a),offset=float(b),ground_median_inv_depth_error=float(err)))
 print(j,stats[-1],flush=True)
# Complete poles with planar ground and distant sky. The model gives relative
# depth only; ground calibration and explicit distance priors are estimates.
ground=np.maximum(-rays[:,:,1]/eye,1/2000)
inv=np.divide(num,den,out=np.where(v>.5,ground,1/2000).copy(),where=den>1e-6)
t=np.clip((v-.63)/.12,0,1);t=t*t*(3-2*t)
inv=inv*(1-t)+ground*t
# Distant skyline occupies the middle/east of this particular panorama. The
# corresponding real geographic range is hundreds of metres, not the near
# relative depths returned by monocular inference. Use a conservative proxy
# distance prior in the known unobstructed upper-skyline region.
east=(u>.3375)&(u<.8125)
distant=east&(v<.495)
# At the true camera, towers' azimuths match raw slots near 0.588 and 0.661.
range_prior=np.interp(u,[0,.3375,.50,.588,.645,.661,.8125,1],[1200,650,650,828,1545,1609,800,1200])
inv=np.where(distant,1/range_prior,inv)
# Upper sky with no nearby source features.
inv=np.where(v<.245,1/2000,inv)
# Smooth only the low-frequency blend; preserve local depth discontinuities.
depth=np.clip(1/inv,.35,2000)
q=np.rint(np.log(depth/.35)/np.log(2000/.35)*65535).astype('uint16')
packed=np.stack((q>>8,q&255,np.zeros_like(q)),axis=-1).astype('uint8')
out=Path('public/panorama');out.mkdir(exist_ok=True)
Image.fromarray(rgb).save(out/'bund-2018.webp',quality=88,method=6)
Image.fromarray(packed).save(out/'depth.webp',lossless=True,method=6)
Image.fromarray(np.uint8(255*(1-np.log(depth/.35)/np.log(2000/.35)))).save('test-depth-preview.png')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta=dict(source='Greg Zaal, Shanghai Bund, 2018, CC0',source_sha256=sha(src),model='Depth Anything V2 Small, ONNX export onnx-community revision 4472b7362082ad9968fee890ca0f1e5aca36b93d, Apache-2.0',model_sha256=sha(model),dimensions=[W,H],distance_encoding='logarithmic 16-bit RG: .35 to 2000 metres',eye_height_estimate=eye,fit=stats,limitations='Single capture. Ground plane and skyline distances are estimated priors, not measured depth. Multiview consistency not established.',files={p.name:sha(p) for p in out.glob('*.webp')})
Path('data/reconstruction/panorama-study.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta,indent=2))
