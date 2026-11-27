








**Project Layout:**

tensor_engine/
├── CMakeLists.txt
├── include/
│   ├── tensor.hpp
│   └── safetensors_loader.hpp
├── src/
│   ├── main.cpp
│   ├── tensor.cpp
│   └── forward.cpp
├── kernels/
│   └── ops.cu
└── tools/
    └── export_model.py