"""Find crash point in pipeline — run models 7 and 8 only."""
import numpy as np
import sys, os, traceback
os.chdir(r'C:\Users\brr33\Downloads\Alzymers')

try:
    import tensorflow as tf
    print("TF OK")
except Exception as e:
    print(f"TF error: {e}")
    sys.exit(1)

try:
    import pywt
    print("pywt OK")
    # Scalogram test
    X_test = np.random.randn(5, 256, 19).astype(np.float32)
    n_scales = 32
    N, T, C = X_test.shape
    scals = np.zeros((N, n_scales, T, C), dtype=np.float32)
    scales = np.arange(1, n_scales+1)
    for i in range(N):
        for ch in range(C):
            coeffs, _ = pywt.cwt(X_test[i, :, ch], scales, 'mexh')
            scals[i, :, :, ch] = np.abs(coeffs[:, :T])
    print(f"Scalogram shape: {scals.shape}")
    print("Scalogram test PASSED")
except Exception as e:
    traceback.print_exc()
    print(f"Scalogram error: {e}")

try:
    # Test image resize
    imgs = np.zeros((5, 64, 64, 3), dtype=np.float32)
    n_ch = 19
    ch_pick = [0, min(9, n_ch-1), min(18, n_ch-1)]
    for i in range(5):
        for ci, ch in enumerate(ch_pick):
            img = scals[i, :, :, ch]
            img_rs = np.array(
                tf.image.resize(img[..., np.newaxis], (64, 64)).numpy()[:, :, 0]
            )
            imgs[i, :, :, ci] = img_rs
    print(f"Image shape: {imgs.shape}")
    print("Image test PASSED")
except Exception as e:
    traceback.print_exc()
    print(f"Image error: {e}")

print("ALL TESTS DONE")
