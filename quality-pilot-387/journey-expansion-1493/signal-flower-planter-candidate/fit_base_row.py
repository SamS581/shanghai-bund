from crop_context import *
import crop_context as cc
from scipy.optimize import least_squares
cc.F=1100;target=[176.,-5.1,518.2]
r=json.load(open(O/'planter-row-fit-private.json'));p=np.array(r['parameters']);points=np.array(r['flowerCenterXYZ']);d=unit(points[1]-points[0]);dxz=unit(d[[0,2]]);n=np.array([-dxz[1],dxz[0]])
# Visible bottom edge of white shell near midpoint of each pot, not floor itself.
obs={
58:[[620,369],[585,354],[552,341],[519,330],[487,316]],
59:[[604,366],[568,360],[531,350],[493,341],[455,332]],
60:[[594,364],[553,358],[514,352],[476,344],[439,339]],
61:[[585,365],[548,360],[509,354],[469,349],[428,342]],
}
hold={62:[[None,None],[None,None],[496,359],[455,353],[414,347]],63:[[565,365],[526,364],[486,361],[None,None],[406,354]]}
def world(q,k):
 along,perp,y,slope=q;xy=points[k][[0,2]]+dxz*along+n*perp;return np.array([xy[0],y+slope*k,xy[1]])
def res(q,rows):return np.concatenate([project(C[i],world(q,k),target)-xy for i,pts in rows.items()for k,xy in enumerate(pts)if xy[0]!=None])
q=least_squares(lambda p:res(p,obs),[0.,-.2,-5.55,.04],bounds=([-.60,-.65,-6.1,-.15],[.60,.65,-5.1,.16]),loss='soft_l1',f_scale=2.).x
print('params',q,'errors',np.linalg.norm(res(q,obs).reshape(-1,2),axis=1),'hold',np.linalg.norm(res(q,hold).reshape(-1,2),axis=1));print('bottom positions',[world(q,k)for k in range(5)])
resr={'parametersAlongPerpBaseYSlope':q.tolist(),'trainMedianPx':float(np.median(np.linalg.norm(res(q,obs).reshape(-1,2),axis=1))),'refinedHoldoutMedianPx':float(np.median(np.linalg.norm(res(q,hold).reshape(-1,2),axis=1))),'whiteShellBottomCandidateXYZ':[world(q,k).tolist()for k in range(5)],'limits':'Source bottom white shell midpoints estimated manually, geometry fixed row horizontal positions, lateral/along offset fitted. Actual black plinth and street ground below not directly measured.'}
(O/'planter-bottom-fit-private.json').write_text(json.dumps(resr,indent=2))
