"""Dedicated direct longitudinal skyline stereo with rectified common world yaw.
Use only native training panoramas separated by 90–300m; holdout whole photos excluded.
No map priors, no monocular fill. Multiple independent reference-depth checks.
"""
import argparse,json,time,os
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import median_filter
from concurrent.futures import ProcessPoolExecutor
def project(q,w,h):
 norm=np.linalg.norm(q,axis=-1);return ((np.arctan2(q[...,0],-q[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(q[...,1]/np.maximum(norm,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
W,H,F=768,384,440.
THETA=np.deg2rad(float(os.environ.get('STEREO_HEADING_DEG','-90')));FRONT=np.array([np.cos(THETA),.05,np.sin(THETA)],np.float32);FRONT/=np.linalg.norm(FRONT)
RIGHT=np.array([-np.sin(THETA),0,np.cos(THETA)],np.float32);UP=np.cross(RIGHT,FRONT);M=np.stack([RIGHT,-UP,FRONT])
X,Y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/F,(np.arange(H,dtype=np.float32)+.5-H/2)/F)
RAYS=FRONT+X[...,None]*RIGHT-Y[...,None]*UP
LEVELS=np.geomspace(180,4000,112).astype(np.float32)
def rectify(root,p):
 rgb=np.array(Image.open(Path('full-originals')/(p['id']+'.jpg')).convert('RGB'));lab=np.array(Image.open(root/'train'/(p['id']+'-labels.png')))
 R=np.array(p['rotationCameraToWorld'],np.float32);q=RAYS@R
 u,v=project(q,rgb.shape[1],rgb.shape[0]);im=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 u,v=project(q,lab.shape[1],lab.shape[0]);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 # Only static architectural pixels above water/horizon. A thin margin
 # supports rooftop edge matching without allowing sky/people to seed points.
 dynamic=cv2.dilate(np.uint8((l>=11)&(l<=18)),np.ones((7,7),np.uint8))>0
 building=(l==2)&~dynamic&(RAYS[...,1]>-.018)
 gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.;mu=cv2.boxFilter(gray,-1,(11,11));std=np.sqrt(np.maximum(cv2.boxFilter(gray*gray,-1,(11,11))-mu*mu,.0001));norm=np.clip((gray-mu)/np.maximum(std,.025),-3,3)
 return im,gray,norm,std,building
def remap(im,u,v,mode=cv2.INTER_LINEAR):return cv2.remap(im,u,v,mode,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
def coords(C0,C1,d):
 delta=(C0-C1)@M.T;z=d+delta[2];z=np.where(z>.05,z,np.nan);return ((X*d+delta[0])/z*F+W/2-.5).astype(np.float32),((Y*d+delta[1])/z*F+H/2-.5).astype(np.float32)
def choose(C,i):
 dist=np.linalg.norm(C-C[i],axis=1);choices=[j for j in np.argsort(abs(dist-175)) if j!=i and 90<=dist[j]<=300]
 # Select both travel directions when available; avoid a cluster of almost
 # identical comparison baselines.
 out=[]
 for j in choices:
    if all(abs(C[j,2]-C[k,2])>30 for k in out):out.append(int(j))
    if len(out)==4:break
 assert len(out)>=3
 return out
def sweep(args):
 root,out,poses,i=args;cv2.setNumThreads(1)
 C=np.array([p['cameraLocalM'] for p in poses],np.float32);ref,rg,rn,rs,rb=rectify(root,poses[i]);js=choose(C,i);others=[rectify(root,poses[j]) for j in js]
 build=cv2.dilate(rb.astype(np.uint8),np.ones((5,5),np.uint8))>0;costs=np.empty((len(LEVELS),H,W),np.float32)
 for k,d in enumerate(LEVELS):
    err=[]
    for j,(_,g,n,s,b) in zip(js,others):
        u,v=coords(C[i],C[j],d);m=(remap(cv2.dilate(b.astype(np.uint8),np.ones((5,5),np.uint8)),u,v,cv2.INTER_NEAREST)>0)&build
        raw=np.minimum(abs(remap(g,u,v)-rg),.4)*1.6+.32*np.minimum(abs(remap(n,u,v)-rn),2.5)
        cnt=cv2.boxFilter(m.astype(np.float32),-1,(5,5));c=cv2.boxFilter(raw*m,-1,(5,5))/np.maximum(cnt,.001);err.append(np.where(cnt>.75,c,3))
    es=np.sort(np.stack(err),axis=0);costs[k]=.42*es[0]+.48*es[1]+.10*es[2]
 ix=costs.argmin(0);best=np.take_along_axis(costs,ix[None],0)[0];second=np.min(np.where(abs(np.arange(len(LEVELS))[:,None,None]-ix)>3,costs,10),axis=0)
 prev=np.take_along_axis(costs,np.maximum(ix-1,0)[None],0)[0];nxt=np.take_along_axis(costs,np.minimum(ix+1,len(LEVELS)-1)[None],0)[0];sub=np.clip(.5*(prev-nxt)/np.maximum(prev-2*best+nxt,1e-6),-.65,.65)
 dep=(LEVELS[0]*np.power(LEVELS[1]/LEVELS[0],ix+sub)).astype(np.float32);smooth=median_filter(dep,size=3)
 # Long baseline and discriminative costs, then cross-reference validation.
 ok=rb&(ix>0)&(ix<len(LEVELS)-1)&(best<.36)&(second-best>.012)&(rs>.013)&(abs(dep-smooth)<.09*dep)
 np.savez_compressed(out/(poses[i]['id']+'-raw.npz'),depth=dep,valid=ok,rgb=ref,margin=second-best,best=best)
 print('long skyline sweep',poses[i]['id'],int(rb.sum()),int(ok.sum()),'baselines',np.round([np.linalg.norm(C[i]-C[j]) for j in js],1).tolist(),flush=True)
 return i
def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('out',type=Path);p.add_argument('--jobs',type=int,default=3);p.add_argument('--expected-train',type=int,default=23);p.add_argument('--references',type=int,default=6);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(2)
 poses=[q for q in json.load(open(a.prepared/'poses.json'))['poses'] if q['role']=='train'];assert len(poses)==a.expected_train
 ids=np.rint(np.linspace(0,len(poses)-1,a.references)).astype(int).tolist();jobs=[(a.prepared,a.out,poses,i) for i in ids if not (a.out/(poses[i]['id']+'-raw.npz')).exists()]
 with ProcessPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(sweep,jobs))
 C=np.array([q['cameraLocalM'] for q in poses],np.float32);raw={i:np.load(a.out/(poses[i]['id']+'-raw.npz')) for i in ids};P=[];RGB=[];S=[];rows=[]
 for i,q in raw.items():
    dep=q['depth'];agree=np.zeros((H,W),np.uint8)
    for j,r in raw.items():
        if i==j or abs(C[i,2]-C[j,2])<40:continue
        u,v=coords(C[i],C[j],dep);target=remap(r['depth'],u,v,cv2.INTER_NEAREST);valid=remap(r['valid'].astype(np.uint8),u,v,cv2.INTER_NEAREST)>0
        dx=(C[i]-C[j])@M.T;expected=dep+dx[2];agree+=valid&(expected>0)&(abs(target-expected)<.045*expected)
    valid=q['valid']&(agree>=1);_,label,st,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8));valid=(label>0)&(st[label,cv2.CC_STAT_AREA]>=5)
    world=C[i]+RAYS*dep[...,None];valid&=(world[...,0]>-1800)&(world[...,0]<3350)&(np.abs(world[...,2])<4500)&(world[...,1]>-5)&(world[...,1]<650)
    P.append(world[valid]);RGB.append(q['rgb'][valid]);S.append(agree[valid]);np.savez_compressed(a.out/(poses[i]['id']+'-east.npz'),world=world,valid=valid,rgb=q['rgb'],depth=dep,agree=agree)
    rows.append({'id':poses[i]['id'],'crossSupportedPixels':int(valid.sum()),'twoReferencePixels':int((valid&(agree>=2)).sum()),'candidatePixels':int(q['valid'].sum())});print('skyline validation',rows[-1],flush=True)
 xyz=np.concatenate(P);rgb=np.concatenate(RGB);support=np.concatenate(S);np.savez_compressed(a.out/'east-points.npz',xyz=xyz,color=rgb,support=support)
 report={'source':f'andreymaznyak / Mapillary CC BY-SA 4.0; {len(poses)} training poses, complete holdouts excluded','referenceViews':rows,'resolution':[W,H],'depthRangeM':[180,4000],'headingDegreesFromEast':float(np.rad2deg(THETA)),'longBaselineRangeM':[90,300],'crossSupportedSamples':len(xyz),'multiReferenceSamples':int((support>=2).sum()),'limits':'Measured static skyline stereo on same training capture, not survey; fuzzy distant reflections and sky excluded by semantic class and consistency.'}
 (a.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
 # Show actual depth evidence for three references.
 fig=Image.new('RGB',(2*W,3*H+68),'#111827');draw=ImageDraw.Draw(fig);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22);draw.text((12,10),'Long-baseline skyline: actual photos / independently supported depth',font=font,fill='white')
 for k,i in enumerate(ids[1:6:2]):
    q=np.load(a.out/(poses[i]['id']+'-east.npz'));dep=q['depth'];v=q['valid'];c=cv2.applyColorMap(np.uint8(np.clip((np.log(dep)-np.log(180))/np.log(4000/180)*255,0,255)),cv2.COLORMAP_TURBO)[...,::-1];c[~v]=25
    fig.paste(Image.fromarray(q['rgb']),(0,42+k*H));fig.paste(Image.fromarray(c),(W,42+k*H))
 fig.save(a.out/'comparison.jpg',quality=90);print(report,flush=True)
if __name__=='__main__':main()
