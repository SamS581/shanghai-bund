"""Independent cross-time train-only camera alignment diagnostic.
Project previously measured dusk world points into shared approximate geographic
directions and match against day/night training frames. Never fit whole heldout colors.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from augment_photoreal_seeds import project
def sample_pnp(P,U,K,M,C,rng):
    if len(P)<25:return {'matches':len(P),'accepted':False,'reason':'insufficient static correspondences'}
    # Camera-centered object coordinates improve conditioning.
    X=P-C;idx=rng.permutation(len(X));n=max(20,int(len(X)*.8));tr,ev=idx[:n],idx[n:]
    if len(ev)<5:return {'matches':len(P),'accepted':False}
    flag,rvec,tvec,inlier=cv2.solvePnPRansac(X[tr].astype(np.float32),U[tr].astype(np.float32),K,None,iterationsCount=1500,reprojectionError=4,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not flag or inlier is None or len(inlier)<15:return {'matches':len(P),'accepted':False,'reason':'PnP failed'}
    ii=tr[inlier[:,0]]
    rvec,tvec=cv2.solvePnPRefineLM(X[ii].astype(np.float32),U[ii].astype(np.float32),K,None,rvec,tvec)
    R=Rotation.from_rotvec(rvec[:,0]).as_matrix();newC=C-R.T@tvec[:,0]
    def errors(R,t,ix):
        Y=X[ix]@R.T+t;V=Y@K.T;return np.linalg.norm(V[:,:2]/V[:,2,None]-U[ix],axis=1)
    prior=errors(M,np.zeros(3),ev);after=errors(R,tvec[:,0],ev);shift=np.linalg.norm(newC-C);angle=np.degrees(Rotation.from_matrix(R@M.T).magnitude())
    before=float(np.median(prior));post=float(np.median(after))
    return {'matches':len(X),'fitInliers':len(ii),'withheldMatches':len(ev),'priorMedianPx':before,'afterMedianPx':post,'translationShiftM':float(shift),'rotationShiftDeg':float(angle),'accepted':bool(post<8 and post<before*.65 and shift<5 and angle<15),'correctedCameraWorldM':newC.tolist(),'correctedRotationWorldToCamera':R.tolist()}
def run(prepared,fine,lighting,out,max_views):
    poses=[v for v in json.load(open(prepared/'poses.json'))['poses'] if v['role']=='train'];Cs=np.array([v['cameraLocalM'] for v in poses]);rng=np.random.default_rng(20261224)
    sift=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.012);bf=cv2.BFMatcher();report=[]
    for mode in ['day','night']:
        root=lighting/mode;m=json.load(open(root/'manifest.json'));rows=[v for v in m['views'] if v['role']=='train'];rows=[rows[i] for i in np.linspace(0,len(rows)-1,min(max_views,len(rows))).astype(int)]
        c=np.loadtxt(root/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0];width,height=1024,768;f=float(c[4])*width/int(c[2]);K=np.array([[f,0,width/2-.5],[0,f,height/2-.5],[0,0,1.]])
        xx,yy=np.meshgrid((np.arange(width,dtype=np.float32)-K[0,2])/f,(np.arange(height,dtype=np.float32)-K[1,2])/f)
        rays=np.stack([xx,yy,np.ones_like(xx)],-1)
        for v in rows:
            id=v['photoId'];C=np.array(v['cameraWorldM']);q=np.array(v['quatWXYZ']);M=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
            target=np.array(Image.open(root/'train/images'/v['name']).resize((width,height),Image.Resampling.LANCZOS));mask=np.array(Image.open(root/'train/masks'/(Path(v['name']).stem+'.png')).resize((width,height),Image.Resampling.NEAREST))
            kp,des=sift.detectAndCompute(cv2.cvtColor(target,cv2.COLOR_RGB2GRAY),mask);pts=np.array([q.pt for q in kp],np.float32);world=rays@M
            matches={};nearest=np.argsort(np.linalg.norm(Cs-C,axis=1))[:4]
            if des is not None:
             for ix in nearest:
                p=poses[ix];sid=p['id'];Q=np.array(p['rotationCameraToWorld']);D=world@Q
                rgb=np.array(Image.open(prepared/(sid+'-rgb.webp')).convert('RGB'));u,w=project(D,rgb.shape[1],rgb.shape[0]);im=cv2.remap(rgb,u.astype('float32'),w.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
                dep=np.load(fine/(sid+'-fine.npz'));valid=dep['valid'];u,w=project(D,valid.shape[1],valid.shape[0]);mx=np.rint(u).astype(int)%valid.shape[1];my=np.rint(w).astype(int).clip(0,valid.shape[0]-1);support=valid[my,mx]&np.isin(dep['lab'][my,mx],[0,1,2,3,4,5,6,7,8,9])
                vk,vd=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),support.astype('uint8')*255)
                if vd is None or len(vd)<2 or len(des)<2:continue
                def mutual(a,b):
                    return {u.queryIdx:u.trainIdx for pair in bf.knnMatch(a,b,k=2) if len(pair)==2 for u,v in [pair] if u.distance<.74*v.distance}
                ab=mutual(vd,des);ba=mutual(des,vd)
                for i,j in ab.items():
                    if ba.get(j)!=i:continue
                    x,y=np.rint(vk[i].pt).astype(int);x=int(np.clip(x,0,width-1));y=int(np.clip(y,0,height-1))
                    if not support[y,x]:continue
                    P=dep['world'][my[y,x],mx[y,x]]
                    if np.linalg.norm(P-C)>100:continue
                    matches.setdefault(j,[]).append(P)
            P=[];U=[]
            for j,q in matches.items():
                q=np.array(q);med=np.median(q,axis=0)
                if len(q)>1 and np.max(np.linalg.norm(q-med,axis=1))>.8:continue
                P.append(med);U.append(pts[j])
            d=sample_pnp(np.array(P),np.array(U),K,M,C,rng)
            d.update({'lighting':mode,'photoId':id});report.append(d);print(json.dumps(d),flush=True)
    out.write_text(json.dumps({'results':report,'limits':'Per-frame train-only PnP diagnostics. No global rigid alignment is adopted; holdout panoramas untouched.'},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('lighting',type=Path);p.add_argument('output',type=Path);p.add_argument('--max-views',type=int,default=5);a=p.parse_args();cv2.setNumThreads(2);run(a.prepared,a.fine,a.lighting,a.output,a.max_views)
