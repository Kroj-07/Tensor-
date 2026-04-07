#include "Tensor.h"
#include <random>
#include <cmath>

//____ 3.1 CONSTRUCTOR _____

size_t Tensor::compute_size(const std::vector<size_t>& shape) const {
    size_t size = 1;
    for (auto s : shape) size *= s;
    return size;
}

Tensor::Tensor(const std::vector<size_t>& shape,
               const std::vector<double>& values) {
    if (shape.size() > 3)
        throw std::invalid_argument("Max 3 dimensions");

    total_size = compute_size(shape);

    if (values.size() != total_size)
        throw std::invalid_argument("Size mismatch");

    this->shape = shape;
    data = new double[total_size];

    for (size_t i = 0; i < total_size; i++)
        data[i] = values[i];
}

// _____ SECCIÓN 4 ______
Tensor::Tensor(const Tensor& other) {
    shape = other.shape;
    total_size = other.total_size;

    data = new double[total_size];
    for (size_t i = 0; i < total_size; i++)
        data[i] = other.data[i];
}

Tensor::Tensor(Tensor&& other) noexcept {
    data = other.data;
    shape = std::move(other.shape);
    total_size = other.total_size;

    other.data = nullptr;
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this == &other) return *this;

    delete[] data;

    shape = other.shape;
    total_size = other.total_size;

    data = new double[total_size];
    for (size_t i = 0; i < total_size; i++)
        data[i] = other.data[i];

    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this == &other) return *this;

    delete[] data;

    data = other.data;
    shape = std::move(other.shape);
    total_size = other.total_size;

    other.data = nullptr;

    return *this;
}

Tensor::~Tensor() {
    delete[] data;
}


// _____ 3.2 Creacion d tensores pre-definidos  _____
Tensor Tensor::zeros(const std::vector<size_t>& shape) {
    size_t size = 1;
    for (auto s : shape) size *= s;

    return Tensor(shape, std::vector<double>(size, 0.0));
}

Tensor Tensor::ones(const std::vector<size_t>& shape) {
    size_t size = 1;
    for (auto s : shape) size *= s;

    return Tensor(shape, std::vector<double>(size, 1.0));
}

#include <random>

Tensor Tensor::random(const std::vector<size_t>& shape, double min, double max) {
    size_t size = 1;
    for (auto s : shape) size *= s;

    std::vector<double> values(size);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dist(min, max);

    for (auto& v : values)
        v = dist(gen);

    return Tensor(shape, values);
}

Tensor Tensor::arange(int start, int end) {
    std::vector<double> values;

    for (int i = start; i < end; i++)
        values.push_back(i);

    return Tensor({values.size()}, values);
}

//extras
Tensor Tensor::apply(const TensorTransform& transform) const {
    return transform.apply(*this);
}

Tensor Tensor::operator+(const Tensor& other) const {
    if (shape != other.shape)
        throw std::invalid_argument("Shape mismatch");

    std::vector<double> result(total_size);

    for (size_t i = 0; i < total_size; i++)
        result[i] = data[i] + other.data[i];

    return Tensor(shape, result);
}

Tensor Tensor::operator-(const Tensor& other) const {
    if (shape != other.shape)
        throw std::invalid_argument("Shape mismatch");

    std::vector<double> result(total_size);

    for (size_t i = 0; i < total_size; i++)
        result[i] = data[i] - other.data[i];

    return Tensor(shape, result);
}

Tensor Tensor::operator*(const Tensor& other) const {
    if (shape != other.shape)
        throw std::invalid_argument("Shape mismatch");

    std::vector<double> result(total_size);

    for (size_t i = 0; i < total_size; i++)
        result[i] = data[i] * other.data[i];

    return Tensor(shape, result);
}

Tensor Tensor::operator*(double scalar) const {
    std::vector<double> result(total_size);

    for (size_t i = 0; i < total_size; i++)
        result[i] = data[i] * scalar;

    return Tensor(shape, result);
}


Tensor Tensor::view(const std::vector<size_t>& new_shape) const {
    size_t new_size = 1;
    for (auto s : new_shape) new_size *= s;

    if (new_size != total_size)
        throw std::invalid_argument("Invalid reshape");

    Tensor result = *this;
    result.shape = new_shape;

    return result;
}

Tensor Tensor::unsqueeze(size_t dim) const {
    if (shape.size() >= 3)
        throw std::invalid_argument("Max 3 dims");

    std::vector<size_t> new_shape = shape;
    new_shape.insert(new_shape.begin() + dim, 1);

    Tensor result = *this;
    result.shape = new_shape;

    return result;
}


Tensor Tensor::concat(const std::vector<Tensor>& tensors, size_t dim) {
    if (tensors.empty())
        throw std::invalid_argument("Empty list");

    std::vector<size_t> new_shape = tensors[0].shape;

    size_t total = 0;
    for (const auto& t : tensors) {
        total += t.shape[dim];
    }

    new_shape[dim] = total;

    std::vector<double> result;

    for (const auto& t : tensors) {
        for (size_t i = 0; i < t.total_size; i++)
            result.push_back(t.data[i]);
    }

    return Tensor(new_shape, result);
}


Tensor dot(const Tensor& a, const Tensor& b) {
    if (a.total_size != b.total_size)
        throw std::invalid_argument("Size mismatch");

    double sum = 0;
    for (size_t i = 0; i < a.total_size; i++)
        sum += a.data[i] * b.data[i];

    return Tensor({1}, {sum});
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.shape.size() != 2 || b.shape.size() != 2)
        throw std::invalid_argument("Must be 2D");

    if (a.shape[1] != b.shape[0])
        throw std::invalid_argument("Incompatible");

    size_t m = a.shape[0];
    size_t n = b.shape[1];
    size_t k = a.shape[1];

    std::vector<double> result(m * n, 0.0);

    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++)
            for (size_t x = 0; x < k; x++)
                result[i*n + j] += a.data[i*k + x] * b.data[x*n + j];

    return Tensor({m, n}, result);
}