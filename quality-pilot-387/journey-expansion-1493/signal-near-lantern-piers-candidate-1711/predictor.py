from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'signal-night-near-lantern-candidate-1708'))
from crops import *
P=Path(__file__).resolve().parent
directions['lower-east']=np.array([.90,-.30,-.40])
def proj(i,k,p):
 f,r,u=setup(directions[k]);v=np.asarray(p)-C[i];return np.array([W/2-.5+F*(v@r)/(v@f),H/2-.5-F*(v@u)/(v@f)])
a=np.array([.5424,0,.8401]);n=np.array([-.8401,0,.5424]);cent={'A':np.array([189.7333,-1.707,487.3776]),'B':np.array([197.3112,-1.773,499.1171])}
views={'A':[(51,'lower-east'),(53,'north'),(52,'north')],'B':[(54,'lower-east'),(53,'south'),(55,'north'),(55,'lower-east'),(52,'south'),(56,'north')]}
if __name__=='__main__':
 for k,c in cent.items():
  print(k)
  for i,v in views[k]:
   print(i,v, [(f'{sgn},{sn}',np.round(proj(i,v,c+.65*sgn*a+.28*sn*n),1).tolist(),np.round(proj(i,v,c+.65*sgn*a+.28*sn*n+[0,-1.07,0]),1).tolist())for sgn in [-1,1]for sn in [-1,1]])
