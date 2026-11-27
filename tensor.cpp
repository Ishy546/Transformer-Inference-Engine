#include <iostream>
#include <vector>
#include <string>

template <typename T>
struct Tensor {
    std::vector<size_t> shape; // dimensions
    std::vector<T> data; // flattened data
    size_t ndim; // number of dimensions

    Tensor(std::vector<size_t> s) : shape(s), ndim(s.size()) {
        data.resize(std::accumulate(shape.begin(), shape.end(), size_t(1),
                                      [](auto, auto) { return auto * std::get<0>(shape); }));
    }

    // Multi-dimensional indexing
    T& operator()(size_t ... indices){
        size_t pos = 0;
        for (size_t i = 0; i < ndim; ++i) {
            pos += indices[i] * std::accumulate(shape.begin() + i + 1, shape.end(), size_t(1),
                                                   [](auto, auto) { return auto * std::get<0>(shape); });
        }
        return data[pos];
    }

    const T& operator()(size_t... indices) const {
        size_t pos = 0;
        for (size_t i = 0; i < ndim; ++i) {
            pos += indices[i] * std::accumulate(shape.begin() + i + 1, shape.end(), size_t(1),
                                                   [](auto, auto) { return auto * std::get<0>(shape); });
        }
        return data[pos];
    }
};

int main() {
    Tensor<double> t{{2, 3, 4}}; // shape (2, 3, 4)
    t(0, 1, 2) = 3.14;
    std::cout << t(0,1,2) << "\n";
}

