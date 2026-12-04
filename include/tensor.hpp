#pragma once

#include <cstddef>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// N-dimensional strided tensor. Either owns a contiguous CPU buffer, or is a
// non-owning view into memory owned by someone else (another tensor, an mmap, ...).
template <typename T>
struct Tensor {
    std::vector<size_t> shape;
    std::vector<size_t> strides;
    std::vector<T> storage;  // owning buffer (empty for views)
    T* data = nullptr;       // points into storage, or external memory for views
    bool owns_data = true;

    Tensor() = default;

    explicit Tensor(std::vector<size_t> s) : shape(std::move(s)) { compute_strides_and_alloc(); }

    // Non-owning view into existing data with custom shape and strides.
    Tensor(T* external_ptr, std::vector<size_t> s, std::vector<size_t> st)
        : shape(std::move(s)), strides(std::move(st)), data(external_ptr), owns_data(false) {
        if (shape.size() != strides.size()) {
            throw std::invalid_argument("shape and strides must have the same rank");
        }
    }

    // `data` points into `storage`, so copies/moves must re-point it.
    Tensor(const Tensor& o)
        : shape(o.shape), strides(o.strides), storage(o.storage), owns_data(o.owns_data) {
        data = owns_data ? storage.data() : o.data;
    }
    Tensor(Tensor&& o) noexcept
        : shape(std::move(o.shape)),
          strides(std::move(o.strides)),
          storage(std::move(o.storage)),
          owns_data(o.owns_data) {
        data = owns_data ? storage.data() : o.data;
        o.data = nullptr;
    }
    Tensor& operator=(Tensor o) noexcept {
        swap(o);
        return *this;
    }
    void swap(Tensor& o) noexcept {
        std::swap(shape, o.shape);
        std::swap(strides, o.strides);
        std::swap(storage, o.storage);  // vector swap keeps buffers alive at the same address
        std::swap(data, o.data);
        std::swap(owns_data, o.owns_data);
    }

    size_t ndim() const { return shape.size(); }
    size_t size(size_t dim) const { return shape.at(dim); }

    size_t numel() const {
        if (shape.empty()) return 1;
        return std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
    }

    bool is_contiguous() const {
        size_t expected = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            if (shape[i - 1] != 1 && strides[i - 1] != expected) return false;
            expected *= shape[i - 1];
        }
        return true;
    }

    template <typename... Indices>
    size_t offset(Indices... indices) const {
        if (sizeof...(indices) != shape.size()) {
            throw std::invalid_argument("Wrong number of indices for tensor dimensions");
        }
        const size_t idx[] = {static_cast<size_t>(indices)...};
        size_t off = 0;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (idx[i] >= shape[i]) throw std::out_of_range("Tensor index out of range");
            off += idx[i] * strides[i];
        }
        return off;
    }

    template <typename... Indices>
    T& operator()(Indices... indices) {
        return data[offset(indices...)];
    }

    template <typename... Indices>
    const T& operator()(Indices... indices) const {
        return data[offset(indices...)];
    }

    // Non-owning view with a new shape over the same (contiguous) memory.
    Tensor view(std::vector<size_t> new_shape) const {
        if (!is_contiguous()) throw std::invalid_argument("view() requires a contiguous tensor");
        size_t n = 1;
        for (size_t d : new_shape) n *= d;
        if (n != numel()) throw std::invalid_argument("view(): element count mismatch");
        std::vector<size_t> st(new_shape.size());
        size_t running = 1;
        for (size_t i = new_shape.size(); i > 0; --i) {
            st[i - 1] = running;
            running *= new_shape[i - 1];
        }
        return Tensor(data, std::move(new_shape), std::move(st));
    }

    std::string shape_str() const {
        std::ostringstream os;
        os << "[";
        for (size_t i = 0; i < shape.size(); ++i) os << (i ? ", " : "") << shape[i];
        os << "]";
        return os.str();
    }

private:
    void compute_strides_and_alloc() {
        strides.resize(shape.size());
        size_t running_stride = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            strides[i - 1] = running_stride;
            running_stride *= shape[i - 1];
        }
        storage.assign(numel(), T{});
        data = storage.data();
        owns_data = true;
    }
};
