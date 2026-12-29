#include <iostream>
#include <thread>

int main() {
    std::cout << "Jetson Nano online! Hardware threads: "
              << std::thread::hardware_concurrency() << "\n";
    return 0;
}
