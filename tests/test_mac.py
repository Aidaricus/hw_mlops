import numpy as np
import tensor_ops
import time

def test_mac():
    batch, n, k, m = 10, 64, 128, 64
    
    A = np.random.rand(batch, n, k).astype(np.float32)
    B = np.random.rand(batch, k, m).astype(np.float32)
    C = np.random.rand(batch, n, m).astype(np.float32)

    print(f"Shapes: A{A.shape}, B{B.shape}, C{C.shape}")

    start = time.time()
    custom_res = tensor_ops.mac_3d(A, B, C)
    end = time.time()
    print(f"Custom C++ impl time: {end - start:.6f} sec")

    start = time.time()
    numpy_res = np.matmul(A, B) + C
    end = time.time()
    print(f"NumPy impl time:      {end - start:.6f} sec")

    if np.allclose(custom_res, numpy_res, atol=1e-5):
        print("Test Passed: Results match")
    else:
        print("Test Failed: Results do not match")
        diff = np.abs(custom_res - numpy_res).max()
        print(f"Max difference: {diff}")
        exit(1)

if __name__ == "__main__":
    test_mac()