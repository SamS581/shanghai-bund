"""Project fine tree-specific 3D support into native source cameras and estimate foliage occupancy/appearance.
Use selected inferred envelope as bound, but inspect actual native vegetation likelihood at small scales.
No reserve source colors in proposed leaf/clump placement.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.spatial import cKDTree
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-south-rooted-trees-1765';O=J/'signal-tree-fine-evidence-1814';O.mkdir(exist_ok=True);rec=json.load(open(A/'south-rooted-trees-public.json'))['treeRecords'];cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));C,R=cal['C'],cal['R'];train=[63,67,73,75,76,77,81,83,84,86];reserved=[69,70,78,79,80,85]
items=[]
for t in rec:
 name=t['name'];raw=np.load(A/t['leafSupportPrivateFile']);P=raw['P'];support=np.load(J/'signal-south-rooted-trees-1763'/f'tree-{name}-support-private.npz')['P'];bound=np.array(t['envelopeBoundsXYZ']);origin=bound[0]
 # Dense sampling inside the already bounded inferred envelope; nearest original support not sufficient by itself.
 step=.25;coords=[np.arange(bound[0,i],bound[1,i]+.01,step)for i in range(3)];q=np.stack(np.meshgrid(*coords,indexing='ij'),-1).reshape(-1,3);dist=cKDTree(P).query(q)[0];q=q[dist<.45];ds=cKDTree(support).query(q)[0];items.append({'name':name,'P':q,'distanceMeasured':ds,'root':np.array(t['forkApproxXYZ']),'groundY':t['groundY'],'colors':[],'votes':[],'vis':[],'sources':[]})
for i in train:
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));H,W=im.shape[:2]
 # green dominance + darkness support. Real tree leaves at dusk include warm/brown foliage and bright highlights.
 # Sample from original native at 5 points per voxel not a generic silhouette; recognize clear building/sky pixels.
 for a in items:
  P=a['P'];ray=P-C[i];dist=np.linalg.norm(ray,axis=1);ray/=dist[:,None];loc=ray@R[i];th=np.arctan2(loc[:,0],-loc[:,2])%(2*np.pi);el=np.arcsin(np.clip(loc[:,1],-1,1));x=th/(2*np.pi)*W-.5;y=(.5-el/np.pi)*H-.5
  rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1).astype(float)/255
  rr,gg,bb=rgb.T;lum=rgb.mean(1);green=(gg-rr>.012)&(gg-bb>.02)&(lum<.60);dark=(lum<.12)&(gg>=rr*.94)&(gg>=bb*.90);sky=(bb-rr>.065)&(bb-gg>.02)&(bb>.38);pale=(lum>.38)&(rgb.max(1)-rgb.min(1)<.12);clearBg=sky|pale|((rr>gg+.045)&(rr>bb+.035)&(lum>.22))
  # A tree can be hidden behind other vegetation; green is corroboration, not proof individual cell is visible.
  # Conservatively reject inferred cells projected into bright sky / facade in multiple separated cameras.
  a['colors'].append(rgb);a['votes'].append((green|dark));a['vis'].append(clearBg);a['sources'].append(i)
 print(i,'native tree evidence',flush=True)
out={'limits':'Fine native green/dark source evidence across ten existing training camera rays inside original bounded selected hull. Inferred cells are not individually measured; correlated vegetation/occlusion possible. Preserve all original supported cores; clear-background votes do not prove a cell is absent. Reserve RGB never used to fit.','trainingRows':train,'reserveRows':reserved,'treeRecords':[]}
for a in items:
 P=a['P'];V=np.stack(a['votes']);B=np.stack(a['vis']);rgb=np.stack(a['colors']);v=V.sum(0);b=B.sum(0);d=a['distanceMeasured'];s=d<.29
 # retain measured and corroborated inferred; carve only where multiple training views clearly disagree.
 keep=s|((v>=5)&(b<=3)&(d<3.7))|((v>=4)&(b<=1)&(d<1.5))
 # Branch-linked clump density varies smoothly from measured support, color agreement and native source lightness.
 palette=np.nanmedian(np.where(V[...,None],rgb,np.nan),axis=0);palette=np.nan_to_num(palette,nan=.10)
 np.savez_compressed(O/f'tree-{a["name"]}-fine-private.npz',P=P,keep=keep,votes=v,background=b,distanceMeasured=d,palette=palette,root=a['root'],groundY=a['groundY'])
 out['treeRecords'].append({'name':a['name'],'candidateFineCells':len(P),'keptFineCells':int(keep.sum()),'nearMeasuredCells':int(s.sum()),'clearBackgroundMultiple':int((b>=4).sum()),'medianGreenVotesKept':float(np.median(v[keep])),'boundsXYZ':[P[keep].min(0).tolist(),P[keep].max(0).tolist()],'rootApproxXYZ':a['root'].tolist(),'groundY':a['groundY']})
(O/'fine-tree-evidence-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
