import argparse,cv2,numpy as np,json
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('frames',type=Path);parser.add_argument('report',type=Path);parser.add_argument('--debug-dir',type=Path);args=parser.parse_args()
from scipy.spatial import cKDTree
cv2.setNumThreads(3)
p=json.load(open('data/reconstruction/mapillary-2026-refined.json'))['poses']+json.load(open('data/reconstruction/mapillary-2026-intermediate.json'))['poses'];p=sorted(p,key=lambda x:-x['cameraLocalM'][2]);C=np.array([v['cameraLocalM'] for v in p],np.float32);R=np.array([v['rotationCameraToWorld'] for v in p],np.float32);up=R[2][:,1];t=C[0]-C[-1];t/=np.linalg.norm(t);lev=up-up.dot(t)*t;lev/=np.linalg.norm(lev);N=lev;h=(C@N).mean()-2.9
im=[cv2.imread(str(args.frames/(v['id']+'.jpg'))) for v in p];resolution=.03;x,z=np.meshgrid(np.arange(-3,19,resolution,dtype=np.float32),np.arange(-10,20,resolution,dtype=np.float32));y=(h-N[0]*x-N[2]*z)/N[1];X=np.stack([x,y,z],-1);sift=cv2.SIFT_create(nfeatures=8000,contrastThreshold=.006);views=[]
for i in range(5):
 d=(X-C[i])@R[i];dist=np.linalg.norm(d,axis=-1);u=np.arctan2(d[...,0],-d[...,2])%(2*np.pi)*2048/(2*np.pi);v=np.arccos(np.clip(d[...,1]/dist,-1,1))*1024/np.pi
 a=cv2.remap(im[i],u.astype('float32'),v.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);col=a.astype('float32')/255;g=col.mean(-1);sat=(col.max(-1)-col.min(-1))/np.maximum(col.max(-1),.01)
 mask=(v>605)&(v<955)&(sat<.23)&(g>.22)&(g<.85)&(dist<12);mask=cv2.erode(mask.astype(np.uint8)*255,np.ones((9,9),np.uint8))
 key,desc=sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),mask);pts=np.array([q.pt for q in key]);xx=pts[:,0]*resolution-3;zz=pts[:,1]*resolution-10;yy=(h-N[0]*xx-N[2]*zz)/N[1];w=np.stack([xx,yy,zz],-1);r=w-C[i];r/=np.linalg.norm(r,axis=-1,keepdims=True)
 views.append((pts,desc,r,w));
 if args.debug_dir:args.debug_dir.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(args.debug_dir/('groundortho-'+str(i)+'.jpg')),a)
 print(i,len(pts),flush=True)
def localmatch(a,b):
 tree=cKDTree(b[0]);out={}
 for i,ix in enumerate(tree.query_ball_point(a[0],2.2/resolution)):
  if len(ix)<2:continue
  ds=np.linalg.norm(b[1][ix]-a[1][i],axis=1);sort=np.argsort(ds)
  if ds[sort[0]]<.74*ds[sort[1]] and ds[sort[0]]<260:out[i]=int(ix[sort[0]])
 return out
res=[]
for i,j in [(0,1),(1,2),(2,3),(3,4),(0,2),(1,3),(2,4)]:
 a,b=views[i],views[j];f=localmatch(a,b);g=localmatch(b,a);pts=[]
 for k,l in f.items():
  if g.get(l)!=k:continue
  rr=np.array([a[2][k],b[2][l]]);cc=np.array([C[i],C[j]]);M=np.eye(3)-rr[:,:,None]*rr[:,None,:];X=np.linalg.solve(M.sum(0),np.einsum('ijk,ik->j',M,cc));v=X-cc;de=(v*rr).sum(-1);e=np.degrees(np.arccos(np.clip(de/np.linalg.norm(v,axis=1),-1,1)))
  if max(e)<.65 and min(de)>0 and max(de)<14 and 1<X[1]<6:
   pts.append(X.tolist())
   pix=[]
   for ii,rrr in zip([i,j],rr):
    d=rrr@R[ii];u=(np.arctan2(d[0],-d[2])%(2*np.pi))*2048/(2*np.pi);v=np.arccos(np.clip(d[1],-1,1))*1024/np.pi;pix.append([float(u),float(v)])
   res.append({'views':[p[i]['id'],p[j]['id']],'xyz':X.tolist(),'pixels':pix,'pairReprojectionDeg':e.tolist()})
 print(i,j,len(pts),flush=True)
 if pts:print('median Y',np.median(np.array(pts),axis=0),flush=True)
args.report.write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0','candidateMatches':res,'limits':'Rectification with provisional initial plane and local reciprocal SIFT; candidate near-ground tracks not yet validated as a common plane.'},indent=2)+'\n')
