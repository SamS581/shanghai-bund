# Ray-traced preview denoising (CP929)
The current packaged Blender 4.3.2 build renders Cycles but reports no built-in Open Image Denoise support. The official Apache-2.0 RenderKit Open Image Denoise 2.4.1 Linux x86-64 archive was downloaded and verified:
https://github.com/RenderKit/oidn/releases/download/v2.4.1/oidn-2.4.1.x86_64.linux.tar.gz
SHA-256: b69ca2443a226ef692ca46bdc4f89995b1e99091f2665b906cbe07e9673e48cc
No third-party binaries are committed.

The executable successfully denoised a raw 960×600 Shanghai physical night frame in about 4s in an initial CPU test (three threads, raw input preserved). Display-color L1 mean change 0.01162. The preview is not a new scene or improved geometry. The exterior, vegetation and paving remain stylized. Validation uses untouched raw renders.

For guide-aware denoising, set Cycles denoising_store_passes=True while use_denoising=False, and render OPEN_EXR_MULTILAYER (32-bit). The default Blender cube smoke test produced combined HDR color, denoising albedo, normal and depth; the external CLI accepted all three guides and returned valid 64×64 output. Tested OpenEXR Python 3.5.5. Guide-aware actual Shanghai scene preview is queued separately. Standard sRGB output (zero exposure) and no artistic grading. Preserve original EXR and PNG. The rendering work is unrelated to public image generators.
