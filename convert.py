import os
import numpy as np
import rasterio

folder = "sentinel_exports/"  # dossier contenant tes NDVI GeoTIFF par date
tifs = sorted([f for f in os.listdir(folder) if f.endswith(".tif")])

frames = []
for tif in tifs:
    with rasterio.open(os.path.join(folder, tif)) as ds:
        img = ds.read(1).astype("float32")
        frames.append(img)

stack = np.stack(frames, axis=0)  # (T, H, W)

np.save("data/sentinel_npy/monsentinel.npy", stack)
print("Done.", stack.shape)
