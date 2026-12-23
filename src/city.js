import * as THREE from 'three';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
import {map,center,shoreline} from './geography.js';

const cube=new THREE.BoxGeometry(1,1,1);
const material=(color,roughness=.83,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
let randomState=829;
function rand(){randomState=(1664525*randomState+1013904223)>>>0;return randomState/4294967296;}
function facadeTexture(modern=false){
  const c=document.createElement('canvas');c.width=256;c.height=256;const g=c.getContext('2d');
  g.fillStyle=modern?'#6a8492':'#b9ab94';g.fillRect(0,0,256,256);
  for(let i=0;i<8000;i++){g.fillStyle=rand()>.5?'#ffffff10':'#2d251e0c';g.fillRect(rand()*256,rand()*256,2,2)}
  if(modern){for(let i=0;i<4;i++){g.fillStyle=i%2?'#859eac':'#71909e';g.fillRect(i*64+3,5,58,233);g.fillStyle='#bbc6c9';g.fillRect(i*64,0,3,256)}g.fillStyle='#edf3f2';g.fillRect(0,241,256,4)}
  else{
    g.fillStyle='#7d7365';g.fillRect(0,0,256,4);g.fillRect(0,235,256,6);
    g.fillStyle='#cabca6';g.fillRect(59,22,138,204);g.fillStyle='#827864';g.fillRect(68,25,120,193);
    g.fillStyle='#36454b';g.fillRect(76,34,104,177);
    g.fillStyle='#53646a';g.fillRect(80,38,45,80);g.fillRect(132,38,44,80);
    g.fillStyle='#ac9b82';g.fillRect(126,34,6,177);g.fillRect(76,120,104,6);
    g.fillStyle='#ded0b8';g.fillRect(53,220,150,10);g.fillRect(60,18,136,8);
  }
  const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=8;return t;
}
function polygonMesh(ring,h,wall,roof){
  const positions=[],uv=[],indices=[];
  for(let i=0;i<ring.length;i++){
    const [x,z]=ring[i],[nx,nz]=ring[(i+1)%ring.length];
    const len=Math.hypot(nx-x,nz-z);if(len<.01)continue;
    const k=positions.length/3,n=Math.max(1,Math.round(len/(wall.map===null?4:4.1))),v=Math.max(1,Math.round(h/3.7));
    positions.push(x,0,z,nx,0,nz,nx,h,nz,x,h,z);uv.push(0,0,n,0,n,v,0,v);
    indices.push(k,k+1,k+2,k,k+2,k+3);
  }
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(indices);geo.computeVertexNormals();
  const o=new THREE.Mesh(geo,wall);
  const shape=new THREE.Shape(ring.map(([x,z])=>new THREE.Vector2(x,-z)));
  const top=new THREE.Mesh(new THREE.ShapeGeometry(shape),roof);top.rotation.x=-Math.PI/2;top.position.y=h;
  const g=new THREE.Group();g.add(o,top);return g;
}
function box(scene,x,y,z,w,h,d,m,rot=0){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.rotation.y=rot;o.receiveShadow=true;scene.add(o);return o}
function cyl(scene,x,y,z,r1,r2,h,m,sides=32){const o=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,sides),m);o.position.set(x,y,z);scene.add(o);return o}
function sphere(scene,x,y,z,r,m,ys=1){const o=new THREE.Mesh(new THREE.SphereGeometry(r,48,24),m);o.position.set(x,y,z);o.scale.y=ys;scene.add(o);return o}
function loft(scene,x,z,sections,mat,sides=48){
  const pts=[],uv=[],ind=[];
  sections.forEach(([y,r,rotation],j)=>{for(let i=0;i<=sides;i++){let a=i/sides*Math.PI*2+rotation;pts.push(x+Math.cos(a)*r,y,z+Math.sin(a)*r);uv.push(i/sides*24,y/4)}if(j)for(let i=0;i<sides;i++){let k=(j-1)*(sides+1)+i;ind.push(k,k+1,k+sides+2,k,k+sides+2,k+sides+1)}});
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(pts,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(ind);geo.computeVertexNormals();const o=new THREE.Mesh(geo,mat);scene.add(o);
}
export function buildCity(scene){
  const historic=material(0xffffff),modern=material(0xffffff,.35,.22),roof=material(0x8a8c82),bronze=material(0x91a59d,.5,.2),stone=material(0xbbad98),dark=material(0x4e666f,.45,.38);
  historic.map=facadeTexture();modern.map=facadeTexture(true);historic.side=modern.side=THREE.DoubleSide;
  const batches=new Map();
  function queue(g){g.updateMatrixWorld(true);g.traverse(o=>{if(!o.isMesh)return;const geom=o.geometry.clone().applyMatrix4(o.matrixWorld);const non=geom.index?geom.toNonIndexed():geom;const list=batches.get(o.material)||[];list.push(non);batches.set(o.material,list);});}
  const special=new Set(['10691100','165792123','376075961','40778038']);
  for(const b of map.west){
    const h=b.height;const m=polygonMesh(b.ring,h,historic,roof);queue(m);
    if(['178407318','178407325','177998986'].includes(b.id)){
      const [x,z]=center(b),front=Math.max(...b.ring.map(p=>p[0]));const accentZ=z;
      if(b.id==='178407318'){box(scene,front-12,h+8,accentZ,13,16,13,stone);box(scene,front-12,h+16,accentZ,14,2,14,stone);const clock=new THREE.Mesh(new THREE.CircleGeometry(2.6,48),material(0xece0c3));clock.rotation.y=Math.PI/2;clock.position.set(front-5.44,h+9.5,accentZ);scene.add(clock);box(scene,front-5.3,h+10.4,accentZ,.12,1.8,.16,dark);box(scene,front-5.3,h+9.5,accentZ+.7,.12,.16,1.4,dark);}
      if(b.id==='178407325'){cyl(scene,front-14,h+1.3,z,11,11,3,stone,40);sphere(scene,front-14,h+3,z,10,bronze,.7)}
      if(b.id==='177998986'){const cone=new THREE.Mesh(new THREE.ConeGeometry(12,19,4),bronze);cone.position.set(front-14,h+9,z);cone.rotation.y=Math.PI/4;scene.add(cone);}
    }
  }
  for(const b of map.east){
    if(!special.has(b.id)){queue(polygonMesh(b.ring,b.height,modern,roof));continue}
    const [x,z]=center(b);
    if(b.id==='165792123'){
      const sections=Array.from({length:100},(_,i)=>{const t=i/99;return [632*t,54*(1-.43*t),t*2.1]});
      // Rounded triangular envelope, sampled into a smooth continuously twisting shell.
      loft(scene,x,z,sections,modern,9);cyl(scene,x,631,z,27,29,2,dark,9);
    }else if(b.id==='10691100'){
      // Two tapered piers and a bridge leave the distinctive trapezoidal aperture open.
      const shape=new THREE.Shape();shape.moveTo(-32,0);shape.lineTo(32,0);shape.lineTo(29,380);shape.lineTo(21,492);shape.lineTo(-21,492);shape.lineTo(-29,380);shape.closePath();
      const hole=new THREE.Path();hole.moveTo(-18,438);hole.lineTo(18,438);hole.lineTo(15,475);hole.lineTo(-15,475);hole.closePath();shape.holes.push(hole);
      const geo=new THREE.ExtrudeGeometry(shape,{depth:44,bevelEnabled:false});
      // Face the waterfront, with the aperture visible from a west/northwest viewpoint.
      const o=new THREE.Mesh(geo,dark);o.rotation.y=-Math.PI/2+.16;o.position.set(x+22,0,z);scene.add(o);
    }else if(b.id==='376075961'){
      for(let i=0;i<12;i++){const y=i*29,r=36*(1-i*.057);cyl(scene,x,y+14.5,z,r*.89,r,29,modern,8);cyl(scene,x,y+27,z,r*.98,r*.98,2,stone,8)}
      for(let i=0;i<5;i++)cyl(scene,x,348+i*11,z,15-i*2.6,17-i*2.6,11,dark,8);
      cyl(scene,x,411.5,z,.6,2,18,dark,16);
    }else{
      const pink=material(0x984f65,.32,.3);cyl(scene,x,190,z,4,8,380,stone);for(const [y,r] of [[95,25],[263,23],[350,7]])sphere(scene,x,y,z,r,pink);
      cyl(scene,x,424,z,.7,2,88,dark);for(let i=0;i<3;i++){const a=i*2*Math.PI/3;const beam=new THREE.Mesh(new THREE.CylinderGeometry(5,5,110,12),stone);const p1=new THREE.Vector3(x+Math.cos(a)*37,0,z+Math.sin(a)*37),p2=new THREE.Vector3(x+Math.cos(a)*7,105,z+Math.sin(a)*7);beam.position.copy(p1).add(p2).multiplyScalar(.5);beam.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),p2.sub(p1).normalize());scene.add(beam)}
    }
  }
  for(const [mat,geometries] of batches){const merged=mergeGeometries(geometries,false);if(!merged)throw new Error('City geometry batch failed');scene.add(new THREE.Mesh(merged,mat));for(const g of geometries)g.dispose();}
}
