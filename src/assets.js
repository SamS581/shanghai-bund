// The normal Vite app loads local static assets. The portable builder instead
// supplies the exact same bytes as data URIs before the inline module executes.
export function assetUrl(path){
 if(window.__bundCompact&&path==='panorama/bund-2018-hd.webp'&&window.__bundAssets?.['panorama/bund-2018.webp'])return window.__bundAssets['panorama/bund-2018.webp'];
 return window.__bundAssets?.[path]??(import.meta.env.BASE_URL+path);
}
