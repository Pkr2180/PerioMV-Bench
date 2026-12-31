"""All design constants. Version 2: bone brightness, bone texture and the bone-loss mix were set against real periapical radiographs (see docs/realism); the rest are design choices."""
VOX = 0.25                      # mm
NX, NY, NZ = 144, 64, 96        # mesiodistal, buccolingual, apical  -> 36 x 16 x 24 mm
Z_CEJ = 8.0                     # mm from top of volume; common CEJ reference plane
CELL = 0.5                      # mm, ground-plane cell
GX, GY = 72, 32                 # ground-plane map (x, y)
DET_W, DET_H, PIX = 160, 112, 0.25
SRC_DIST, DET_DIST = 300.0, 12.0   # mm from volume centre
VIEWS = [(0., 0.), (-15., 0.), (15., 0.), (0., -12.), (0., 12.)]  # nominal (horizontal, vertical) degrees
# nominal linear attenuation, 1/cm (relative ordering matters; uncalibrated)
MU = dict(air=0.0, soft=0.16, marrow=0.08, trab=1.30, cort=1.05, lamina=0.95, dentin=1.50, enamel=2.30, pulp=0.30, metal=9.0)
# fine grid used to build and project the anatomy; it extends past the 36 x 16 mm label area so that no edge is visible
VF = 0.125; FX, FY, FZ = 384, 128, 256; X0, Z0 = -6.0, -4.0
HR = 2                           # released images are 320 x 224 at 0.125 mm; the loader averages 2 x 2 to 160 x 112 for the reference models
LOSS_MED, LOSS_SD = 0.90, 1.35   # log-normal patient-level crest depth below the CEJ (mm), set on half of the real reference sites
TAU = 0.14                       # trabecular thickness parameter
WALLS = ["one_wall", "two_wall", "three_wall", "crater"]
MATCH_MM = 2.0
SURGICAL_MM = 3.0                # intrabony depth at which the EFP S3 guideline (R3.7) recommends regenerative surgery for residual deep pockets
DOMAINS = {   # photons per pixel, blur sigma (px), gamma, scatter fraction, pose jitter sd (deg), metal
 "source":     dict(n0=10000, blur=0.5, gamma=1.0, scatter=0.05, jit=1.0, metal=False, sharp=0.0),
 "low_dose":   dict(n0=150,  blur=0.5, gamma=1.0, scatter=0.05, jit=1.0, metal=False, sharp=0.0),
 "plate":      dict(n0=5000, blur=1.5, gamma=0.6, scatter=0.25, jit=1.0, metal=False, sharp=0.0, dust=True),
 "vendor_lut": dict(n0=10000, blur=0.5, gamma=1.8, scatter=0.05, jit=1.0, metal=False, sharp=1.5),
 "angulation": dict(n0=10000, blur=0.5, gamma=1.0, scatter=0.05, jit=4.0, metal=False, sharp=0.0),
 "metal":      dict(n0=10000, blur=0.5, gamma=1.0, scatter=0.05, jit=1.0, metal=True,  sharp=0.0),
 "compound":   dict(n0=300,  blur=1.2, gamma=0.7, scatter=0.20, jit=3.0, metal=True,  sharp=0.0),
}
ELONG = 5.0                      # buccolingual elongation of trabeculae
TRAB_VOX = (2.8, 4.0)            # trabecular field scale in fine voxels
