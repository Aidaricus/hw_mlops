#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <iostream>

namespace py = pybind11;

py::array_t<float> mac_3d(py::array_t<float> input_a, py::array_t<float> input_b, py::array_t<float> input_c) {
    
    py::buffer_info buf_a = input_a.request();
    py::buffer_info buf_b = input_b.request();
    py::buffer_info buf_c = input_c.request();

    if (buf_a.ndim != 3 || buf_b.ndim != 3 || buf_c.ndim != 3)
        throw std::runtime_error("All inputs must be 3D tensors");

    long batch = buf_a.shape[0];
    long n = buf_a.shape[1];
    long k = buf_a.shape[2];
    long m = buf_b.shape[2];

    if (buf_b.shape[0] != batch || buf_c.shape[0] != batch)
        throw std::runtime_error("Batch size mismatch");
    if (buf_b.shape[1] != k)
        throw std::runtime_error("Matrix dimensions mismatch (A columns != B rows)");
    if (buf_c.shape[1] != n || buf_c.shape[2] != m)
        throw std::runtime_error("C dimensions mismatch with result shape");

    auto result = py::array_t<float>({batch, n, m});
    py::buffer_info buf_result = result.request();

    float *ptr_a = static_cast<float *>(buf_a.ptr);
    float *ptr_b = static_cast<float *>(buf_b.ptr);
    float *ptr_c = static_cast<float *>(buf_c.ptr);
    float *ptr_res = static_cast<float *>(buf_result.ptr);

    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                float sum = 0.0f;
                for (int p = 0; p < k; ++p) {
                    float val_a = ptr_a[b * (n * k) + i * k + p];
                    float val_b = ptr_b[b * (k * m) + p * m + j];
                    
                    sum += val_a * val_b;
                }
                float val_c = ptr_c[b * (n * m) + i * m + j];
                
                ptr_res[b * (n * m) + i * m + j] = sum + val_c;
            }
        }
    }

    return result;
}

PYBIND11_MODULE(tensor_ops, m) {
    m.doc() = "pybind11 plugin for 3D Tensor MAC";
    m.def("mac_3d", &mac_3d, "A function that performs (A * B + C) on 3D tensors");
}