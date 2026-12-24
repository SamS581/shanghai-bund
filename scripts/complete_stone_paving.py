"""Complete a physically coherent slab surface across the known walkable
strip. Original observed pavement is preserved separately. Training atlas
provides broad bands and measured illumination, local holes explicitly
inferred. Existing licensed stone sample supplies fine material in WebGL."""
import argparse,json,math
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d,median_filter
from checkpoint230_regularize_paving import smooth

def main():
 p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('route',type=Path);p.add_argument('out',type=Path);p.add_argument('--tiles',nargs='*');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(2)
 m=json.load(open(a.scene/'scene-manifest.json'));route=json.load(open(a.route));pav=m['pavement'];path=np.array(m['splat']['routePointsM']);path=path[path[:,2].argsort()];tiles=[];report=[]
 for t in pav['tiles']:
  if a.tiles and t['tile'] not in a.tiles:continue
  arr=np.asarray(Image.open(a.scene/t['file']).convert('RGBA'));h,w=arr.shape[:2];x0,z0,x1,z1=t['boundsXZ'];s=t['texelM'];x=x0+(np.arange(w)+.5)*s;z=z0+(np.arange(h)+.5)*s;X,Z=np.meshgrid(x,z);cx=np.interp(z,path[:,2],path[:,0]);dx=X-cx[:,None]
  rgb=arr[:,:,:3].astype(np.float32)/255;obs=arr[:,:,3]>250;central=obs&(abs(dx)<4.5);lum=rgb.mean(2);median=np.median(rgb[central],axis=0)
  # Broad warm light pools remain; strong isolated dark silhouettes and
  # jagged photogrammetric holes are not treated as stone albedo.
  good=obs&(lum>.55*median.mean())&(lum<1.8*median.mean())
  broad,den=smooth(rgb,good,1.4/s)
  broad=np.where(den[...,None]>.025,broad,median);broad=np.clip(broad,.2,.85)
  # Estimate longitudinal dark bands using rectified Hough line evidence.
  g=cv2.cvtColor(arr[:,:,:3],cv2.COLOR_RGB2GRAY);valid=cv2.erode(central.astype(np.uint8),np.ones((9,9),np.uint8));edges=cv2.Canny(cv2.GaussianBlur(g,(0,0),1.2),15,35)*valid
  lines=cv2.HoughLinesP(edges,1,np.pi/180,30,minLineLength=30,maxLineGap=10);theta=0.
  if lines is not None:
   d=lines.reshape(-1,4)[:,2:]-lines.reshape(-1,4)[:,:2];le=np.linalg.norm(d,axis=1);ang=((np.arctan2(d[:,1],d[:,0])+np.pi/4)%(np.pi/2))-np.pi/4;hist,bins=np.histogram(ang,np.deg2rad(np.arange(-45,46,2)),weights=le);best=(bins[hist.argmax()]+bins[hist.argmax()+1])/2;sel=abs(ang-best)<np.deg2rad(5);theta=float(np.average(ang[sel],weights=le[sel])) if sel.any() else float(best)
  V=-np.sin(theta)*(X-x0)+np.cos(theta)*(Z-z0);vmin=V.min();vi=np.floor((V-vmin)/s).astype(np.int32);n=vi.max()+1;pro=np.zeros(n);count=np.zeros(n);res=lum-broad.mean(2)
  bins=vi[central];values=res[central];order=np.argsort(bins);bins=bins[order];values=values[order];idx=np.r_[0,np.flatnonzero(np.diff(bins))+1,len(bins)]
  for i,j in zip(idx[:-1],idx[1:]):
   k=bins[i];count[k]=j-i
   if j-i>=15:pro[k]=np.median(values[i:j])
  ok=count>=15;pro=np.interp(np.arange(n),np.flatnonzero(ok),pro[ok]);pro=gaussian_filter1d(median_filter(pro,size=7),2)
  stripe=np.clip(np.interp(V.ravel(),vmin+np.arange(n)*s,pro).reshape(h,w),-.19,.05)
  surface=np.clip(broad+stripe[...,None]*.85,0,1)
  # Derive the actual rail line from the same geographic route fixture inputs.
  old=11.8+(z+63.9)*.045;north=route['rail']['xAtZMinus64']+route['rail']['dxDz']*(z+64);b=np.clip((-z-58)/14,0,1);b=b*b*(3-2*b);edge=old*(1-b)+north*b
  for key in ['railNorthExtension','railExtension']:
   ns=route[key]['nodes'];sel=z<ns[-1]['zM'] if key=='railNorthExtension' else z>12
   edge[sel]=cx[sel]+np.maximum(3.5,np.interp(z[sel],[q['zM'] for q in ns],[q['offsetM'] for q in ns]))
  corridor=(X>=cx[:,None]-6.5)&(X<=edge[:,None]+.06)
  blend=np.clip((dx+7.0)/.5,0,1)*np.clip((edge[:,None]+.25-X)/.3,0,1)
  # All inside central strip uses coherent base; observed outside is retained.
  blend=np.maximum(blend*corridor,.0);out=rgb*(1-blend[...,None])+surface*blend[...,None];alpha=np.where(corridor,255,arr[...,3])
  # Seamless handoff at borders is not a survey, but stable during translation.
  image=np.dstack((np.rint(out*255).astype(np.uint8),alpha.astype(np.uint8)));name='coherent-'+t['file'];Image.fromarray(image,'RGBA').save(a.out/name,compress_level=4)
  nt=dict(t);nt['file']=name;nt['modelledCompletionAreaM2']=float(np.sum(corridor&~obs)*s*s);nt['stoneAngleDeg']=float(np.degrees(theta));tiles.append(nt)
  rr={'tile':t['tile'],'observedAreaM2':t['observedAreaM2'],'modelledCompletionAreaM2':nt['modelledCompletionAreaM2'],'angleDeg':nt['stoneAngleDeg'],'limits':'Coherent texture completion on fitted plane, derived broad photo bands and illumination; high-frequency material and slab size modeled.'};report.append(rr);print(rr,flush=True)
 (a.out/'manifest.json').write_text(json.dumps({'tiles':tiles,'planeYXZ':pav['planeYXZ'],'planeBands':pav['planeBands'],'limits':'Modeled stone pavement completion, original observed tiles unchanged.'},indent=2));(a.out/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
