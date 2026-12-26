from sweep_surface import *
from scipy.optimize import least_squares
# fit footprint in common observed strip axis; flexible width and length, no unsupported other pad.
# Near pad end region directly visible except person obscures landward in64, and near other in66; train clear views.
nearA=b({65:[310,369],66:[300,384],68:[347,413],69:[368,408]})
nearB=b({64:[285,423],65:[295,442],68:[420,459],69:[451,444]})
farA=p({59:[358,351],60:[379,355],61:[386,366],62:[398,378],63:[405,381]})
farB=p({59:[463,386],60:[464,385],61:[471,391],62:[470,392],63:[475,393]})
# Source lines land/fire side: fit riverward pad edge long horizon points, extend only where visible.
lineB={('b',64):[[290,423],[1000,428]],('b',65):[[297,443],[1000,391]],('b',66):[[303,454],[1000,351]],('b',68):[[420,459],[850,292]],('b',69):[[452,446],[865,291]],('p',59):[[0,456],[430,390]],('p',60):[[0,470],[420,398]],('p',63):[[0,553],[435,407]]}
def Q(p):
 s0,s1,t0,t1,dh=p
 st=np.array([[s0,t0],[s0,t1],[s1,t0],[s1,t1]])
 return xyz(st,dh)
def f(p):
 q=Q(p);err=[]
 for j,obs in enumerate([nearA,nearB,farA,farB]):
  # farA corner may be obstructed, only weak influence
  for (k,i),xy in obs.items():err.extend((project(i,q[j],k)-xy)*(.3 if j==2 else 1))
 for (k,i),pts in lineB.items():
  p0,p1=project(i,q[[1,3]],k)
  for pp in pts:
   d=p1-p0;rr=np.array(pp)-p0;err.append((d[0]*rr[1]-d[1]*rr[0])/np.linalg.norm(d))
 # height offset fit limited by existing local plane, potential local patch seam
 err.append(p[-1]*20)
 return err
x=least_squares(f,[.7,34,-6,-2.35,0],bounds=([-1,28,-7.5,-3.5,-.000001],[2,38,-4.5,-1.2,.000001]),loss='soft_l1',f_scale=2).x
q=Q(x);rep={'paramsS0_S1_Tland_Triver_Yoffset':x.tolist(),'corners':q.tolist(),'medianAbsoluteComponentError':float(np.median(abs(np.array(f(x))))),'limits':'Far landward corner partly occluded, constrained by broad pad shape and approximate same axis; candidate not survey.'}
print(rep);(O/'seat-pad-fit-public.json').write_text(json.dumps(rep,indent=2))
for kind,ids in [('b',[64,65,66,68,69,70]),('p',[59,60,61,62,63,64,65])]:
 prefix='bench'if kind=='b'else'planter';folder=J/('signal-lower-planter-candidate'if kind=='b'else'signal-flower-planter-candidate')
 for i in ids:
  im=Image.open(folder/f'{prefix}-view-{i}-private.jpg');dr=ImageDraw.Draw(im);tar=BT if kind=='b'else PT;vv=basis(C[i],tar)[0]
  for a,b in [(0,1),(0,2),(1,3),(2,3)]:
   pa,pb=q[a].copy(),q[b].copy();za=(pa-C[i])@vv;zb=(pb-C[i])@vv
   if za<=.15 and zb<=.15:continue
   if za<=.15:pa=pa+(pb-pa)*(.15-za)/(zb-za)
   if zb<=.15:pb=pb+(pa-pb)*(.15-zb)/(za-zb)
   pp=project(i,np.array([pa,pb]),kind);dr.line([tuple(z)for z in pp],fill='cyan',width=2)
  im.save(O/f'seat-fit-{kind}{i}-private.jpg')
