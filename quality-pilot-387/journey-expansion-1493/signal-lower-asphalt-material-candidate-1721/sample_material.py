from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
O=Path(__file__).parent;A=O.parent/'signal-bund-center-structure-candidate-1719/recovery-private'
# All patches on training crops only; manual selection of unoccupied matte road and lower gray paving.
P={
67:{'asphalt': [[(340,338),(510,324),(535,326),(365,342)],[(365,345),(445,338),(465,341),(390,349)]],
'paving':[[(95,508),(230,487),(245,518),(108,541)],[(175,540),(238,532),(253,551),(183,561)]]},
68:{'asphalt':[[(390,339),(555,325),(570,328),(407,343)],[(415,347),(495,340),(515,343),(435,351)]],
'paving':[[(145,512),(250,495),(265,517),(156,537)],[(155,550),(265,531),(279,555),(170,580)]]},
69:{'asphalt':[[(420,339),(600,325),(610,329),(440,344)],[(440,348),(530,340),(548,343),(460,352)]],
'paving':[[(205,505),(350,487),(360,514),(220,537)],[(235,550),(355,530),(370,553),(250,578)]]}}
def srgb2lin(x):
 x=x/255.;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
S={}
for i,g in P.items():
 im=Image.open(A/f'source{i}-west-photo-private.jpg').convert('RGB');q=np.array(im);annot=im.copy();d=ImageDraw.Draw(annot)
 S[i]={}
 for label,polys in g.items():
  allpix=[]; patches=[]
  for poly in polys:
   m=Image.new('L',im.size);ImageDraw.Draw(m).polygon(poly,fill=1);pix=q[np.asarray(m)>0].astype(float)
   lum=np.mean(pix,1);sat=(pix.max(1)-pix.min(1))/(pix.max(1)+1)
   # rejection of saturated vehicle/vegetation and white lines; percentile trimmed symmetrically for stable estimate
   good=(sat<.33)&(lum>=np.percentile(lum,8))&(lum<=np.percentile(lum,92));pix=pix[good]
   allpix.append(pix);patches.append({'poly':poly,'kept':len(pix),'median_srgb':np.median(pix,0).tolist()})
   d.line(poly+[poly[0]],fill='#ff0033'if label=='asphalt'else '#00ff88',width=2)
  pix=np.concatenate(allpix);S[i][label]={'patches':patches,'n':len(pix),'srgb_q10_50_90':np.percentile(pix,[10,50,90],axis=0).tolist(),'linear_q10_50_90':np.percentile(srgb2lin(pix),[10,50,90],axis=0).tolist()}
 annot.save(O/f'source{i}-patch-audit-private.jpg')
json.dump(S,open(O/'measurements-private.json','w'),indent=2)
for label in ['asphalt','paving']:
 vals=np.array([S[i][label]['srgb_q10_50_90'] for i in S]);lin=np.array([S[i][label]['linear_q10_50_90'] for i in S]);print(label,'count',sum(S[i][label]['n']for i in S),'per-view median',vals[:,1],'equal-camera quantiles sRGB',np.median(vals,0),'linear',np.median(lin,0))
