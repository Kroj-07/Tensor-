#include "Tensor.h"
#include "TensorTransform.h"
#include <iostream>

int main() {

    Tensor input = Tensor::random({1000,20,20}, 0, 1);

    Tensor reshaped = input.view({1000,400});

    Tensor W1 = Tensor::random({400,100}, 0, 1);
    Tensor b1 = Tensor::random({1000, 100}, 0, 1); 
    Tensor layer1 = matmul(reshaped, W1) + b1;

    ReLU relu;
    Tensor activated1 = layer1.apply(relu);

    Tensor W2 = Tensor::random({100,10}, 0, 1);
    Tensor b2 = Tensor::random({1000, 10}, 0, 1);   
    Tensor output = matmul(activated1, W2) + b2;

    Sigmoid sig;
    output = output.apply(sig);

     // ========== EJEMPLO DE EJECUCIÓN (agregado al final) ==========
    /*std::cout << "\n========== RESULTADOS ==========\n" << std::endl;
    std::cout << "Input shape: [1000, 20, 20]" << std::endl;
    std::cout << "After view: [1000, 400]" << std::endl;
    std::cout << "After layer1: [1000, 100]" << std::endl;
    std::cout << "After ReLU: [1000, 100]" << std::endl;
    std::cout << "After layer2: [1000, 10]" << std::endl;
    std::cout << "After Sigmoid: [1000, 10]" << std::endl;
    
    const double* resultados = output.getData();
    std::cout << "\nPrimeras 5 salidas (probabilidades):" << std::endl;
    for(int i = 0; i < 5; i++) {
        std::cout << resultados[i] << " ";
    }
    std::cout << "\n" << std::endl;
    
    std::cout << "Red neuronal ejecutada exitosamente!" << std::endl; 
    */
    
    return 0;
}