import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.backend import SimRobot

r = SimRobot()
img = r.frame("front")
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
# grigio: bassa saturazione, luminosita' media; escludo il tavolo (beige, saturo) e il robot (giallo)
mask = ((hsv[..., 1] < 40) & (hsv[..., 2] > 60) & (hsv[..., 2] < 200)).astype(np.uint8)
mask[:150] = 0                                  # via cielo/sfondo
n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
u, v = cent[i]; print("blob area", stats[i, cv2.CC_STAT_AREA], "centroid px", round(u, 1), round(v, 1))
true = r.block_pos()
# il centroide del blob sta ~a meta' altezza del cubo (z=0.015)
for zq in (0.015, 0.02, 0.03):
    e = r.pixel_to_table(u, v, z=zq); print(f"  z={zq}: est {e[:2].round(3)}  err {np.linalg.norm(e[:2]-true[:2])*1000:.1f} mm")
est = r.pixel_to_table(u, v, z=0.03)
print("estimated", est.round(3), "true", true.round(3), "error mm", round(float(np.linalg.norm(est[:2] - true[:2])) * 1000, 1))
