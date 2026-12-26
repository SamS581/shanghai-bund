"""Original typographic sign asset based on observed 2016 118F north window labeling;
no photo pixels. Noto Sans CJK is used for original vector glyph rendering, OFL.
Position/dimensions estimated. Only north sign is documented on 118F; do not invent
same graphic south based on differently styled 119F source.
"""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parent
W,H=512,1024
im=Image.new('RGBA',(W,H),(0,0,0,0));d=ImageDraw.Draw(im)
bold='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc';reg='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fg=(5,97,91,255)
def txt(label,y,size,path):
 f=ImageFont.truetype(path,size,index=2); box=d.textbbox((0,0),label,font=f);x=(W-(box[2]-box[0]))/2-box[0]
 d.text((x,y-box[1]),label,font=f,fill=fg)
txt('北',70,205,bold)
txt('NORTH',296,74,bold)
txt('118F',658,100,reg)
txt('546M',772,100,reg)
im.save(D/'north-118f-sign.png')
n=np.load(D/'shanghai-118f-nav-candidate.npz');P=n['outer_boundary'];C=P.mean(0);Y=float(n['walk_floor_y'])
a=P-C; idx=int(np.argmin(np.abs(np.angle(np.exp(1j*(np.arctan2(a[:,1],a[:,0])+np.pi/2))))))
# mid-points of actual candidate panel geometry
j=(idx+1)%len(P);p=P[idx];q=P[j];t=(q-p)/np.linalg.norm(q-p); inward=np.array([-t[1],t[0]])
center=(p+q)/2+inward*.0355; width=.78;height=1.56; y0=Y+1.70
def pos(q,y):return [q[0],y,q[1]]
k=center-t*width/2;l=center+t*width/2
vertices=np.array([pos(k,y0),pos(l,y0),pos(l,y0+height),pos(k,y0+height)],np.float32)
tri=np.array([[0,1,2],[0,2,3]],np.int32)
uv=np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)
np.savez_compressed(D/'north-118f-sign-decal.npz',vertices=vertices,triangles=tri,uv=uv)
report={'text':'北 NORTH 118F 546M','source':'https://commons.wikimedia.org/wiki/File:Shanghai_Tower_Aussichtsplattform.jpg','sourceAuthor':'O.S.','sourceLicense':'CC BY-SA 4.0','sourceLicenseURL':'https://creativecommons.org/licenses/by-sa/4.0','note':'Original typographic reconstruction, observed text layout only, no reused photo pixels. Font Noto Sans CJK SC Regular/Bold SIL OFL 1.1; render output is art, not redistributed font software. Placement/dimensions approximate. Transparent undecorated area must remain optically transparent (alpha=0).','panelIndex':idx,'widthM':width,'heightM':height,'lowerY':y0,'planeWorldXYZ':vertices.tolist(),'texture':'north-118f-sign.png','mesh':'north-118f-sign-decal.npz','worldFrame':'[x east,y up,z south]'}
(D/'north-118f-sign-public.json').write_text(json.dumps(report,indent=2));print(report)
