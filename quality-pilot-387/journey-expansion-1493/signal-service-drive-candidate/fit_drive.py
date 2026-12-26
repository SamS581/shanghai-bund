import sys
from pathlib import Path
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
prow=json.load(open(J/'signal-flower-planter-candidate/signal-flower-row-geometry-v1-public.json'))['moduleRows']
a=np.array(prow[0]['shellCenterXZ']);d=unit(np.array(prow[7]['shellCenterXZ'])-a);n=np.array([-d[1],d[0]])
print('axis',a,d,n)
# White dashed lane center observations, from source crops. Line orientation from multiple observed dash centers,
# not matching identical dashes. Opposite source curb visible under second planter row.
obs={
55:[[720,305],[742,321],[762,336]],
57:[[635,306],[669,319],[710,336],[730,345]],
58:[[570,302],[611,315],[651,325],[681,333]],
59:[[580,331],[620,341],[675,347],[716,352]],
60:[[542,334],[600,341],[654,350],[704,354]],
61:[[570,343],[625,349],[675,357],[706,360]],
}
curb={
57:[[672,273],[780,307],[870,335]],
58:[[620,274],[713,300],[806,326]],
59:[[529,281],[634,306],[738,325]],
60:[[485,295],[586,314],[682,329]],
61:[[433,300],[551,318],[654,332]],
62:[[396,312],[493,326],[577,339]],
}
# fit longitudinal axis angle relative to observed near planter row; y slope shared by road center and far curb.
# Road line extends only bounded span of observed adjacent planter modules.
def X(p,s,t):
 off,ang,Y0,sl,cs,edge=p;dd=d*np.cos(ang)+n*np.sin(ang);nn=-d*np.sin(ang)+n*np.cos(ang);xz=a+dd*s+nn*t
 return np.array([xz[0],Y0+sl*s+cs*(t-off),xz[1]])
def lineerr(i,xy,q):
 a1,b1=project(i,np.array(q),'p');v1=b1-a1;v2=np.array(xy)-a1
 return (v1[0]*v2[1]-v1[1]*v2[0])/np.linalg.norm(v1)
def fun(p):
 off,ang,Y0,sl,cs,edge=p;err=[]
 for i,pp in obs.items():
  q=[X(p,0,off),X(p,10,off)]
  err.extend([lineerr(i,xy,q)for xy in pp])
 for i,pp in curb.items():
  q=[X(p,0,edge),X(p,10,edge)]
  err.extend([lineerr(i,xy,q)*.6 for xy in pp])
 err.extend([ang*20,cs*20])
 return err
p=least_squares(fun,[3.4,0,-5.72,.035,0,6.4],bounds=([1.6,-.16,-6.4,-.08,-.07,4.4],[5.2,.16,-5.1,.09,.07,9]),loss='soft_l1',f_scale=2).x
rep={'paramsCenterOffset_AngleRelativeToNearRow_RoadYAtS0_SlopeAlong_SlopeAcross_FarCurbOffset':p.tolist(),'observedLaneMedianPx':float(np.median([abs(lineerr(i,xy,[X(p,0,p[0]),X(p,10,p[0])])) for i,pp in obs.items()for xy in pp])),'observedCurbMedianPx':float(np.median([abs(lineerr(i,xy,[X(p,0,p[-1]),X(p,10,p[-1])])) for i,pp in curb.items()for xy in pp])),'lineResiduals':{i:[float(lineerr(i,xy,[X(p,0,p[0]),X(p,10,p[0])]))for xy in pp]for i,pp in obs.items()},'curbResiduals':{i:[float(lineerr(i,xy,[X(p,0,p[-1]),X(p,10,p[-1])]))for xy in pp]for i,pp in curb.items()}}
print(rep)
(O/'drive-fit-public.json').write_text(json.dumps(rep,indent=2))
for i in range(55,66):
 im=Image.open(J/'signal-flower-planter-candidate'/f'planter-view-{i}-private.jpg');dr=ImageDraw.Draw(im)
 for col,t in [('lime',p[0]),('orange',p[-1]),('cyan',.8)]:
  q=project(i,np.array([X(p,0,t),X(p,9.7,t)]),'p');dr.line([tuple(q0)for q0 in q],fill=col,width=2)
 im.save(O/f'fit-{i}-private.jpg')
