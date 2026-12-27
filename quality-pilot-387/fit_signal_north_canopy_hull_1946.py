"""Multi-view visual-hull support for north bank mature roadside canopy.
Training perspective images and manually conservative foliage boundaries only; no reserve57.
A hull is silhouette-consistent volume, not dense photogrammetric leaf geometry.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
from scipy.ndimage import binary_closing,binary_opening,binary_fill_holes,label
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vegetation-1946';O.mkdir(exist_ok=True);A=J/'signal-night-calibrated-1934'
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');W,H,F=1400,1000,720.;f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
poly={
47:[(0,399),(37,375),(111,371),(180,378),(254,398),(316,425),(352,454),(387,447),(435,456),(470,481),(486,519),(440,535),(375,535),(342,524),(278,533),(185,544),(78,560),(0,553)],
50:[(0,415),(60,393),(118,380),(185,385),(260,410),(326,440),(361,454),(407,456),(463,481),(477,519),(424,532),(353,529),(270,545),(155,558),(50,564),(0,558)],
53:[(19,447),(70,425),(141,413),(205,417),(273,422),(329,439),(375,458),(413,462),(466,485),(484,516),(440,534),(367,536),(315,529),(223,546),(146,557),(75,538),(22,501)],
56:[(40,458),(93,435),(150,424),(218,424),(285,430),(337,450),(377,468),(435,464),(478,490),(492,521),(446,536),(372,538),(304,536),(227,543),(145,555),(79,537),(41,501)],
59:[(73,476),(124,455),(175,434),(230,433),(291,437),(349,460),(394,473),(443,471),(482,494),(499,521),(454,535),(388,539),(324,535),(249,550),(166,549),(108,527),(75,500)],
62:[(155,483),(205,461),(253,447),(310,448),(362,463),(405,480),(454,476),(492,497),(506,522),(461,536),(392,537),(337,541),(269,548),(209,540),(156,515)],
65:[(250,478),(289,455),(331,451),(383,460),(425,477),(462,478),(497,497),(505,520),(472,537),(406,533),(355,540),(302,542),(262,518)],
68:[(285,482),(322,461),(375,458),(415,471),(455,483),(497,497),(511,521),(466,539),(407,539),(351,545),(299,524)]}
t=np.array([.570771,.821109]);n=np.array([-.821109,.570771]);origin=np.array([185.,500.]);step=.75
q=np.arange(-115,36,step);d=np.arange(5.,52,step);y=np.arange(-1.5,18,step);Q,A,Y=np.meshgrid(q,d,y,indexing='ij');X=np.stack([origin[0]+Q*t[0]+A*n[0],Y,origin[1]+Q*t[1]+A*n[1]],-1)
hits=np.zeros(Q.shape,np.uint8);vis=np.zeros(Q.shape,np.uint8);totals=[]
for i,points in poly.items():
 src=np.asarray(Image.open(J/'signal-night-calibrated-1934'/f'dusk-reference-{i}-private.jpg').convert('RGB'),dtype=float)/255
 mask=Image.new('L',(W,H));ImageDraw.Draw(mask).polygon(points,fill=255);shape=np.asarray(mask)>0
 red,green,blue=src.transpose(2,0,1);rgb=src.mean(2);color=(green>red*.80)&(green>blue*1.02)&(rgb<.58)&(rgb>.035)
 valid=shape&color;valid=binary_closing(valid,iterations=6);valid=binary_fill_holes(valid)&shape
 # Exclude deepest sky/photographic background. This is a soft occupancy envelope.
 Image.fromarray(np.uint8(valid)*255).save(O/f'{i}-canopy-mask-private.png')
 delta=X-D['C'][i];depth=delta@f;px=np.round((W-1)/2+F*(delta@r)/np.maximum(depth,.01)).astype(int);py=np.round((H-1)/2-F*(delta@u)/np.maximum(depth,.01)).astype(int)
 sees=(depth>8)&(px>=0)&(px<W)&(py>=0)&(py<H);ok=sees&valid[np.clip(py,0,H-1),np.clip(px,0,W-1)]
 hits+=ok.astype(np.uint8);vis+=sees.astype(np.uint8);totals.append({'row':i,'greenMaskPixels':int(valid.sum()),'visibleVoxelCount':int(sees.sum()),'supportedVoxelCount':int(ok.sum())})
support=(hits>=3)&(hits>=np.ceil(vis*.72))&(vis>=3)
# Remove isolated support and thin hanging voxels, leave explicit uncertainty and coordinate constraint.
lab,count=label(support);counts=np.bincount(lab.ravel());keep=np.flatnonzero(counts>=15);keep=keep[keep!=0];support=np.isin(lab,keep)
# Distinct regions by q intervals for branch-linked crown placement, no extrapolation.
pts=X[support];local=np.stack([Q,A,Y],-1)[support]
np.savez_compressed(O/'canopy-hull-private.npz',points=pts.astype(np.float32),local=local.astype(np.float32),hits=hits[support],visible=vis[support])
bins=[]
for z in np.arange(-115,36,8):
 x=local[(local[:,0]>=z)&(local[:,0]<z+8)] if len(local)else np.empty((0,3))
 if len(x)>8:bins.append({'southQRange':[float(z),float(z+8)],'voxels':len(x),'centreLocal':np.median(x,axis=0).tolist(),'boundsLocal10_90':np.percentile(x,[10,90],axis=0).tolist()})
rep={'limits':'Silhouette visual hull from eight training perspective sources with color/shape mask. Coarse .75m voxels, conservative source agreement; occlusion, dark foliage and distant repeated crowns produce uncertainty. Not dense stereo, source exact trees, or render improvement. Reserve57 excluded. No trees placed across upper path.','originXZ':origin.tolist(),'alongXZ':t.tolist(),'acrossXZ':n.tolist(),'gridStepM':step,'sourceRows':list(poly),'supportedVoxels':len(pts),'multiViewSupportMedian':float(np.median(hits[support]))if len(pts)else None,'localBounds':np.percentile(local,[0,50,100],axis=0).tolist()if len(pts)else [],'coverageBins':bins,'perSource':totals}
(O/'canopy-hull-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
