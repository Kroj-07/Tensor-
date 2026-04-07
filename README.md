# Tensor++

## Descripción
Librería de tensores en C++ con soporte hasta 3 dimensiones. Incluye operaciones matemáticas, funciones de activación (ReLU, Sigmoid) y una red neuronal de ejemplo.

## Estructura
├── main.cpp # Red neuronal ejemplo
├── Tensor.h/cpp # Clase Tensor
├── TensorTransform.h/cpp # ReLU y Sigmoid
└── README.md


## Compilación y ejecución

### Windows (MinGW)
```bash
g++ main.cpp Tensor.cpp TensorTransform.cpp -o main.exe
main.exe

// Crear tensores
Tensor input = Tensor::random({1000, 20, 20}, 0, 1);
Tensor W1 = Tensor::random({400, 100}, 0, 1);
Tensor b1 = Tensor::random({1000, 100}, 0, 1);

// Operaciones
Tensor reshaped = input.view({1000, 400});
Tensor layer1 = matmul(reshaped, W1) + b1;

// Activación
ReLU relu;
Tensor activated = layer1.apply(relu);
