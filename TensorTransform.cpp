#include "TensorTransform.h"
#include <cmath>

Tensor ReLU::apply(const Tensor& t) const {
    std::vector<double> result(t.getTotalSize());
    
    const double* t_data = t.getData();
    for (size_t i = 0; i < t.getTotalSize(); i++)
        result[i] = std::max(0.0, t_data[i]);
    
    return Tensor(t.getShape(), result);
}

Tensor Sigmoid::apply(const Tensor& t) const {
    std::vector<double> result(t.getTotalSize());
    
    const double* t_data = t.getData();
    for (size_t i = 0; i < t.getTotalSize(); i++)
        result[i] = 1.0 / (1.0 + std::exp(-t_data[i]));
    
    return Tensor(t.getShape(), result);
}