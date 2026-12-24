"""Find elevated river-edge stereo peaks, triangulate bright shade centers
across training panoramas and validate on completely held-out photos.
No extrapolated lattice lamps are promoted to measured fixtures.
"""
import argparse,json,itertools
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from prepare_mapillary_pilot import rays,project

def main():
 p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('report',type=Path);p.add_argument('--figure',type=Path);p.add_argument('--prepared',type=Path);p.add_argument('--fine',type=Path);p.add_argument('--ground',type=Path);p.add_argument('--min-z',type=float,default=-115);p.add_argument('--max-z',type=float,default=-13);a=p.parse_args();cv2.setNumThreads(2)
 if a.prepared:
    poses=json.load(open(a.prepared/'poses.json'))['poses'];train=[q for q in poses if q['role']=='train'];hold={q['id']:q for q in poses if q['role']=='holdout'}
    pa,pb,pc=json.load(open(a.ground))['planeYXZ'];track=np.array(sorted([q['cameraLocalM'] for q in train],key=lambda q:q[2]))
 else:
    meta=json.load(open('data/reconstruction/mapillary-route.json'));pa,pb,pc=meta['ground']['planeYXZ']
    train=[q['pose'] for q in meta['views']];hold={q['id']:q for file in ['mapillary-pilot-split.json','mapillary-north-poses.json'] for q in json.load(open('data/reconstruction/'+file))['poses'] if q['role']=='holdout'}
    assert set(hold)==set(meta['wholeHoldoutIds'])
 assert not set(hold)&{q['id'] for q in train}
 def gy(x,z):return pa*x+pb*z+pc
 P=[];S=[]
 for i,p0 in enumerate(train):
    if a.prepared:
        f=np.load(a.fine/(p0['id']+'-fine.npz'));x=f['world'][f['valid']]
        cx=np.interp(x[:,2],track[:,2],track[:,0]);edge=cx+6.3;tolerance=3.6
    else:
        q=meta['views'][i];D=np.array(Image.open(Path('public')/(q['assetBase']+'-depth.webp')).convert('RGB'));v=D[...,2]==255
        dep=.4*np.exp((D[...,0].astype(np.float32)*256+D[...,1])/65535*np.log(1800/.4));x=(np.asarray(p0['cameraLocalM'])+(rays(D.shape[1],D.shape[0])@np.array(p0['rotationCameraToWorld']).T)*dep[...,None])[v]
        edge=11.8+(x[:,2]+64)*.045;tolerance=1.3
    h=x[:,1]-gy(x[:,0],x[:,2]);k=(abs(x[:,0]-edge)<tolerance)&(x[:,2]>a.min_z)&(x[:,2]<a.max_z)&(h>3.5)&(h<4.7)
    P.append(x[k]);S.append(np.full(k.sum(),i))
 P=np.concatenate(P);S=np.concatenate(S)
 hist,b=np.histogram(P[:,2],bins=np.arange(a.min_z-1,a.max_z+3,.15));peaks,_=find_peaks(gaussian_filter1d(hist.astype(float),1),height=2.2,distance=35,prominence=1)
 seeds=[]
 for i in peaks:
    z=(b[i]+b[i+1])/2;sel=abs(P[:,2]-z)<.5;n=len(np.unique(S[sel]))
    if n>=3 and sel.sum()>=10:seeds.append((np.median(P[sel],axis=0),int(sel.sum()),n))
 # Read each source photo once. Keep 3840x1920 for pixel-scale geometry.
 imgs={}
 for q in train+list(hold.values()):
    im=np.array(Image.open(a.cache/(q['id']+'.jpg')).convert('RGB'));imgs[q['id']]=cv2.resize(im,(3840,1920),interpolation=cv2.INTER_AREA)
 def pix(P,q):return np.array(project((np.array(P)-np.array(q['cameraLocalM']))@np.array(q['rotationCameraToWorld']),3840,1920))
 def observe(q,seed):
    C=np.array(q['cameraLocalM']);dist=np.linalg.norm(seed-C)
    if not 3<dist<29:return []
    u,v=pix(seed,q);rad=int(np.clip(560/dist,20,80));cx=int(round(float(u)));cy=int(round(float(v)))
    if cx-rad<0 or cx+rad>=3840 or cy-rad<0 or cy+rad>=1920:return []
    crop=imgs[q['id']][cy-rad:cy+rad+1,cx-rad:cx+rad+1];r,g,bl=cv2.split(crop)
    mask=np.uint8((r>212)&(g>204)&(bl>150)&(r.astype(int)-bl.astype(int)>8))
    n,_,stats,cent=cv2.connectedComponentsWithStats(mask,8);candidates=[]
    for i in range(1,n):
      x0,y0,w,h,count=stats[i];mx,my=cent[i];err=np.hypot(mx-rad,my-rad)
      if 9<=count<=6000 and .45<h/max(w,1)<3.1 and err<rad*.92 and .19<w*dist*2*np.pi/3840<1.5:
       candidates.append({'uv':np.array([cx-rad+mx,cy-rad+my]),'width':int(w),'height':int(h),'score':err-.08*np.sqrt(count)})
    return sorted(candidates,key=lambda o:o['score'])[:4]
 def ray(q,uv):
    u,v=uv;az=(u+.5)/3840*2*np.pi;el=(.5-(v+.5)/1920)*np.pi
    return np.array(q['rotationCameraToWorld'])@np.array([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)])
 def triang(q,o,r,t):
    C=np.array(q['cameraLocalM']);D=np.array(r['cameraLocalM']);u=ray(q,o['uv']);v=ray(r,t['uv']);w=np.linalg.lstsq(np.stack([u,-v],axis=1),D-C,rcond=None)[0]
    if min(w)<0:return None
    X=C+u*w[0];Y=D+v*w[1];return (X+Y)/2 if np.linalg.norm(X-Y)<.5 else None
 fixtures=[]
 for seed,count,n in seeds:
    obs=[(q,observe(q,seed)) for q in train];obs=[(q,o) for q,o in obs if o]
    def inliers(X):
     good=[]
     for q,oo in obs:
      u=pix(X,q);o=min(oo,key=lambda r:np.linalg.norm(r['uv']-u));e=float(np.linalg.norm(o['uv']-u))
      if e<6:good.append((q,o,e))
     return good
    best=None
    for (q,oo),(r,tt) in itertools.combinations(obs,2):
      if np.linalg.norm(np.array(q['cameraLocalM'])-r['cameraLocalM'])<3:continue
      for o,t in itertools.product(oo,tt):
       X=triang(q,o,r,t)
       if X is None or np.linalg.norm(X-seed)>1.4 or not 3.3<X[1]-gy(X[0],X[2])<4.9:continue
       good=inliers(X);score=(len(good),-sum(e for _,_,e in good))
       if best is None or score>best[0]:best=(score,X,good)
    if best is None or len(best[2])<3:continue
    _,X,good=best
    fit=least_squares(lambda x:np.concatenate([pix(x,q)-o['uv'] for q,o,_ in good]),X,loss='soft_l1',f_scale=2);X=fit.x;good=inliers(X)
    if len(good)<3 or np.linalg.norm(X-seed)>1.4:continue
    widths=[o['width']*np.linalg.norm(X-q['cameraLocalM'])*2*np.pi/3840 for q,o,_ in good]
    heights=[o['height']*np.linalg.norm(X-q['cameraLocalM'])*np.pi/1920 for q,o,_ in good]
    vals=[]
    for q in hold.values():
      options=observe(q,X)
      if not options:continue
      e=min(float(np.linalg.norm(pix(X,q)-o['uv'])) for o in options)
      vals.append({'id':q['id'],'reprojectionPxAt3840':e,'within10px':e<10})
    fixtures.append({'centerWorldM':X.tolist(),'heightAboveFittedGroundM':float(X[1]-gy(X[0],X[2])),'diameterEstimateM':float(np.median(widths)),'luminousHeightEstimateM':float(np.median(heights)),'seedStereoPixels':count,'seedViews':n,'fitViews':len(good),'medianReprojectionPxAt3840':float(np.median([e for _,_,e in good])),'holdoutCentroids':vals})
    print(fixtures[-1],flush=True)
 fixtures.sort(key=lambda q:-q['centerWorldM'][2]);report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, modified static measurements','candidatePeaks':len(seeds),'fixtures':fixtures,'limits':'Measured stereo and multi-view bright shade centroids; no extrapolated lamps. Unmatched intervals are unverified, not confirmed absent. Shape and pole materials remain modeled. Holdout centroids are automatic proximity-based diagnostics only.'}
 a.report.write_text(json.dumps(report,indent=2)+'\n')
 if a.figure:
    im=Image.new('RGB',(1280,400),'#f8fafc');draw=ImageDraw.Draw(im);draw.text((22,13),'Actual stereo measurements and triangulated lamp centers along the waterfront',fill='#111827')
    for x,y,z in P:
     u=64+(a.max_z-z)*1150/(a.max_z-a.min_z);v=340-(y-gy(x,z))*57;draw.point((u,v),fill='#64748b')
    for z in range(int(np.ceil(a.min_z/10)*10),int(a.max_z),10):
     u=64+(a.max_z-z)*1150/(a.max_z-a.min_z);draw.line((u,50,u,340),fill='#d1d5db');draw.text((u-10,352),str(z)+'m',fill='#111827')
    for f in fixtures:
     x,y,z=f['centerWorldM'];u=64+(a.max_z-z)*1150/(a.max_z-a.min_z);v=340-f['heightAboveFittedGroundM']*57;draw.ellipse((u-7,v-7,u+7,v+7),outline='#b91c1c',width=3);draw.text((u-19,v-27),str(f['fitViews'])+' views',fill='#b91c1c')
    draw.text((20,375),'Red: triangulated from training photos; gray: direct stereo. Unobserved interval not inferred.',fill='#334155');im.save(a.figure)
 print('Fitted',len(fixtures),'of',len(seeds),flush=True)
if __name__=='__main__':main()
