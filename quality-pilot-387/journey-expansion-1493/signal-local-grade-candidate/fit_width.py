exec(open('fit_stair.py').read().split('# Test whether')[0])
# Use mapped source guard orientation, not yaw boundary minimum. 
p4=least_squares(lambda p:residual(np.r_[p,ang0],[60,61,62,63]),[.0,-2.95,.32,.175],bounds=([-2.,-3.4,.18,.09],[2.,-2.45,.60,.25]),loss='soft_l1',f_scale=1.).x
p=np.r_[p4,ang0];d=np.array([np.cos(ang0),0,np.sin(ang0)]);n=np.array([-np.sin(ang0),0,np.cos(ang0)])
# First nosing apparent side intersection, not guard coping top.
clicks={'left':{60:[686,245],61:[644,251],62:[603,265],63:[543,287],64:[525,299]},'right':{63:[634,291],64:[599,303]}}
def xyz(t,k=0):
 q=origin+d*(p[0]+p[2]*k)+n*t;q[1]=p[1]-p[3]*k;return q
results={}
for name,obs2 in clicks.items():
 z=least_squares(lambda t:np.concatenate([project(C[i],xyz(t[0]),target)-v for i,v in obs2.items()if i!=64]),[4.4 if name=='left'else .4],bounds=([-.5],[5.5]),loss='soft_l1',f_scale=2.).x[0];e={i:float(np.linalg.norm(project(C[i],xyz(z),target)-v))for i,v in obs2.items()};print(name,z,e);results[name]={'tM':float(z),'errorsPx':e,'worldXYZ':xyz(z).tolist()}
print('p fixed',p,'width',results['left']['tM']-results['right']['tM'])
r={'parametersFixedGuardAxis':p.tolist(),'trainMedianLinePx':float(np.median(abs(residual(p,[60,61,62,63])))),'appearanceReserve64MedianLinePx':float(np.median(abs(residual(p,[64])))),'endpointLateral':results,'estimatedClearWidthM':results['left']['tM']-results['right']['tM'],'limits':'First tread apparent endpoints manually digitized; right edge only one fit source and one disjoint check, physical clear width not surveyed. Fixed guard axis avoids yaw boundary/longitudinal degeneracy.'}
(O/'stair-fixed-axis-fit-private.json').write_text(json.dumps(r,indent=2))
