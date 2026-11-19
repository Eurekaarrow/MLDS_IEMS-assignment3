"""Convert the course .npy files (pickled object arrays) into a plain .npz once.
The pickles were inspected first: they only reference numpy array-reconstruction functions."""
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
tr = np.load(os.path.join(D, "Assignment3-data", "train_data.npy"), allow_pickle=True)
te = np.load(os.path.join(D, "Assignment3-data", "test_data.npy"), allow_pickle=True)
out = {}
for i, c in enumerate(tr):
    out[f"x{i}"] = np.asarray(c["images"], np.float32); out[f"y{i}"] = np.asarray(c["labels"], np.int64)
out["x_test"] = np.asarray(te[0]["images"], np.float32); out["y_test"] = np.asarray(te[0]["labels"], np.int64)
np.savez_compressed(os.path.join(D, "femnist.npz"), **out)
print("wrote", os.path.join(D, "femnist.npz"))
