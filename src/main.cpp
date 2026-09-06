#include "modules/head/SDBHead.hpp"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <thread>
std::atomic<bool> g_running{true};

void handleSignal(int){
    g_running = false;
}

int main(){
    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);
    

    try {
        SDBHead head;
        head.start();

        // Roda HEAD até receber sinal para parada
        while(g_running){
            std::this_thread::sleep_for(
                std::chrono::milliseconds(200)
            );
        }

        head.stop();
    } catch(const std::exception& e){
        std::cerr << "Erro " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}