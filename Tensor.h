#pragma once
#include <vector>
#include <stdexcept>
#include <initializer_list>

class TensorTransform;
class ReLU;
class Sigmoid;

class Tensor {
private:
    double* data;
    std::vector<size_t> shape;
    size_t total_size;

    size_t compute_size(const std::vector<size_t>& shape) const;

public:

    const double* getData() const { return data; }
    size_t getTotalSize() const { return total_size; }
    const std::vector<size_t>& getShape() const { return shape; }

    // 3.1 Constructor principal
    Tensor(const std::vector<size_t>& shape,
           const std::vector<double>& values);

    // Regla de los 5 (Sección 4)
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    // 3.2 Métodos estáticos
    static Tensor zeros(const std::vector<size_t>& shape);
    static Tensor ones(const std::vector<size_t>& shape);
    static Tensor random(const std::vector<size_t>& shape, double min, double max);
    static Tensor arange(int start, int end);

    // 5.2 apply
    Tensor apply(const TensorTransform& transform) const;

    // 6 operadores
    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator*(double scalar) const;

    // 7 view / unsqueeze
    Tensor view(const std::vector<size_t>& new_shape) const;
    Tensor unsqueeze(size_t dim) const;

    // 8 concat
    static Tensor concat(const std::vector<Tensor>& tensors, size_t dim);

    // 9 friends
    friend Tensor dot(const Tensor& a, const Tensor& b);
    friend Tensor matmul(const Tensor& a, const Tensor& b);
    friend class ReLU;
    friend class Sigmoid;
};

#include "TensorTransform.h"
