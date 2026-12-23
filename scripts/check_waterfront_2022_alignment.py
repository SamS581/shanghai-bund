import pycolmap as c,numpy as np
import sys
r=c.Reconstruction(sys.argv[1])
ims={im.name:im for im in r.images.values()}
marks={'HSBC spire':[(1,407,583),(6,41,370),(7,175,354)],'Customs roof':[(1,475,568),(6,181,376),(7,407,391)],'Peace tip':[(1,622,606),(6,405,470),(7,695,536)]}
X=[]
for name,obs in marks.items():
 A=[];B=[]
 for i,u,v in obs:
  im=ims[f'{i:02}.jpg'];d=im.cam_from_world().rotation.matrix().T@np.r_[im.camera.cam_from_img([u,v]),1.];d/=np.linalg.norm(d);M=np.eye(3)-np.outer(d,d);A.append(M);B.append(M@im.projection_center())
 xyz=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0];X.append(xyz)
 print(name,xyz,[float(np.linalg.norm(ims[f'{i:02}.jpg'].project_point(xyz)-[u,v])) for i,u,v in obs])
print('distance ratio',np.linalg.norm(X[0]-X[1]),np.linalg.norm(X[1]-X[2]))
# Similarity using 3 approximate model landmarks. The control fit must not be confused with a survey.
Y=np.array([[-78,52,192],[-66,79.2,120],[-87,77,-160]])
X=np.array(X);Xc=X-X.mean(0);Yc=Y-Y.mean(0);U,s,V=np.linalg.svd(Xc.T@Yc);m=np.eye(3);m[-1,-1]=np.linalg.det(U@V);Rot=U@m@V;scale=np.trace(np.diag(s)@m)/np.sum(Xc**2);T=Y.mean(0)-scale*X.mean(0)@Rot
print('scale',scale,'fit residuals',np.linalg.norm(scale*X@Rot+T-Y,axis=1),'rotation',Rot)
for name,im in ims.items(): print(name,scale*im.projection_center()@Rot+T)
