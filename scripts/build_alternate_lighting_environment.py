"""Partial actual day/night sky radiance and approximate exposure tint.
Use training-only perspective captures with rigid orientation correction.
Unobserved sky receives smooth continuation. Near geometry remains unchanged;
alternate full-walk appearance is explicitly approximate.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt,gaussian_filter
def main():
 p=argparse.ArgumentParser();p.add_argument('lighting',type=Path);p.add_argument('rigid',type=Path);p.add_argument('ground',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1);rigid=json.load(open(a.rigid))['results'];atlas=np.asarray(Image.open(a.ground/'ground-native.png').convert('RGBA'));dusk=np.median(atlas[atlas[...,3]>250,:3]/255.,axis=0);W,H=1024,512;u,v=np.meshgrid((np.arange(W,dtype=np.float32)+.5)/W,(np.arange(H,dtype=np.float32)+.5)/H);az=u*2*np.pi;el=(.5-v)*np.pi;world=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1);variants={}
 for mode in ['day','night']:
  root=a.lighting/mode;m=json.load(open(root/'manifest.json'));train=[v for v in m['views'] if v['role']=='train'];rr=np.array(rigid[mode]['worldFromRelativeModel']);cam=np.loadtxt(root/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0];w,h=map(int,cam[2:4]);fx,fy,cx,cy=map(float,cam[4:8]);cols=[];weights=np.zeros((H,W),np.float32);rgbSum=np.zeros((H,W,3),np.float32);floor=[]
  for q in train:
   R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix()@rr.T;xyz=world@R.T;z=xyz[...,2];px=(fx*xyz[...,0]/np.maximum(z,.001)+cx).astype(np.float32);py=(fy*xyz[...,1]/np.maximum(z,.001)+cy).astype(np.float32);rgb=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'),np.float32)/255.;mask=np.asarray(Image.open(root/'train/masks'/(Path(q['name']).stem+'.png')).convert('L'))>200
   k=(z>0)&(px>4)&(px<w-5)&(py>4)&(py<h*.16)&(el>np.deg2rad(9));col=cv2.remap(rgb,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);weight=k.astype(np.float32);rgbSum+=col*weight[...,None];weights+=weight
   g=rgb[int(h*.83):];ms=mask[int(h*.83):];k=ms&(g.max(-1)-g.min(-1)<.22)&(g.mean(-1)>.035)&(g.mean(-1)<.85);floor.append(g[k][::10])
  sky=rgbSum/np.maximum(weights[...,None],1);obs=weights>=2;assert obs.sum()>100
  tiled=np.tile(obs,(1,3));idx=distance_transform_edt(~tiled,return_distances=False,return_indices=True);rgb=np.tile(sky,(1,3,1));filled=rgb[idx[0],idx[1]][:,W:2*W];sm=gaussian_filter(filled,sigma=(8,8,0),mode=('nearest','wrap','nearest'));display=np.where(obs[...,None],.75*sky+.25*sm,sm);display=np.clip(display,0,1)
  # Below-horizon sky is only a background fill. Water is handled separately.
  below=np.clip((.5-el/np.pi)-.5,0,.5);display*=1-.30*below[...,None]
  Image.fromarray(np.uint8(display*255+.5)).save(a.out/(mode+'-sky.png'),compress_level=3)
  ff=np.concatenate([v for v in floor if len(v)]);median=np.median(ff,axis=0);ratio=np.clip(median/np.maximum(dusk,.01),.18,1.35)
  if mode=='day':water=[.88,.92,.97]
  else:water=[.32,.36,.42]
  variants[mode]={'skyFile':mode+'-sky.png','farFile':'shared-far-'+mode+'.ply','nearTint':ratio.tolist(),'groundTint':ratio.tolist(),'waterTint':water,'skyObservedUpperFraction':float(obs[:H//2].mean()),'pavementMedianRGB':median.tolist(),'duskMedianRGB':dusk.tolist(),'lightingStudy':'Approximate relight of fixed full-route geometry; localized source color measured, unobserved appearance inferred.'}
  print(mode,variants[mode],flush=True)
 (a.out/'lighting-variants.json').write_text(json.dumps(variants,indent=2))
if __name__=='__main__':main()
