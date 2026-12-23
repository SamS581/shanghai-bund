// Fixed photographic comparison cameras. These are not playable positions.
// See docs/REFERENCE_VIEWS.md for source, camera fitting and limitations.
export const referenceViews={
 pudong:{position:[.1,1.68,-198.8],yaw:-1.81137644,pitch:.252089089,roll:-.0232376795,fov:34.3762,width:960,height:427},
 july2026:{position:[23.7947924,1.68,-81.454625],yaw:-1.6279654,pitch:.1989228,roll:-.03,fov:53.760552,width:960,height:720},
 bund:{position:[69.8,1.68,264.7],yaw:48.2*Math.PI/180,pitch:.095,roll:0,fov:51.3,width:960,height:640}
};
export function applyReference(camera,view){
 camera.position.set(...view.position);camera.rotation.set(view.pitch,view.yaw,view.roll,'YXZ');camera.fov=view.fov;camera.updateProjectionMatrix();
}
