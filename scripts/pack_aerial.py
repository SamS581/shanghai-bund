"""Pack the aerial dense depth surface, preserving measured edge discontinuities.
The photo is projected onto explicit 3D geometry, not a panorama sphere."""
import json,base64,gzip,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt,median_filter
root=Path(sys.argv[1]);source=Path(sys.argv[2]);track=json.load(open('data/reconstruction/aerial-track.json'));stats=json.load(open(root/'stats.json'));p=np.load(root/'dense.npz');d=p['depth'];valid=p['valid'];mask=p['mask'];K=p['K'];R=p['R'];t=p['t'];A=np.array(track['A']);T=np.array(track['T']);scale=track['scale'];h,w=d.shape
yy,xx=np.indices((h,w));rays=np.stack([xx,yy,np.ones_like(xx)],2)@np.linalg.inv(K).T
dist,nearest=distance_transform_edt(~valid,return_indices=True);md=median_filter(d,3);depth=np.where(valid,md,md[tuple(nearest)]);keep=mask&(dist<=3)
xyz=((rays*depth[:,:,None]-t)@R)@A.T*scale+T
keep&=(xyz[:,:,0]>-650)&(xyz[:,:,0]<250)&(xyz[:,:,1]>-25)&(xyz[:,:,1]<230)&(xyz[:,:,2]>-510)&(xyz[:,:,2]<400)
stride=2;datum=np.array([-100.,0.,-70.]);q=np.rint((xyz[::stride,::stride]-datum)*20).astype('<i2');ok=keep[::stride,::stride];q[~ok]=-32768
# Use a rectified, higher-resolution frame aligned to the same camera rays.
tw,th=1600,900
rgb=cv2.resize(cv2.imread(str(source)),(tw,th),interpolation=cv2.INTER_AREA)
K2=K.copy();K2[:2]*=tw/w
# Known SIMPLE_RADIAL coefficient from this calibrated sequence.
import pycolmap as c
rec=c.Reconstruction(sys.argv[3]);k=rec.cameras[1].params[-1];maps=cv2.initUndistortRectifyMap(K2,np.array([k,0,0,0,0]),None,K2,(tw,th),cv2.CV_32FC1)
rgb=cv2.cvtColor(cv2.remap(rgb,*maps,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
alpha=cv2.resize(np.uint8(mask)*255,(tw,th),interpolation=cv2.INTER_NEAREST);rgb[alpha==0]=0
Image.fromarray(np.dstack([rgb,alpha])).save('public/video/aerial-bund-surface.webp',quality=82,method=6)
out={'datum':datum.tolist(),'scaleQuantization':.05,'height':q.shape[0],'width':q.shape[1],'sourceSize':[w,h],'stride':stride,'positionsGzip':base64.b64encode(gzip.compress(q.tobytes(),mtime=0)).decode(),'texture':'aerial-bund-surface.webp','verticalFov':float(np.degrees(2*np.arctan(h/(2*K[1,1])))),'directSupport':stats['support_fraction'],'packedVertices':int(ok.sum()),'stats':stats,'sourceView':'011.jpg'}
Path('data/reconstruction/aerial-dense.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print('Packed vertices',ok.sum(),'fov',out['verticalFov'],'stats',stats)
