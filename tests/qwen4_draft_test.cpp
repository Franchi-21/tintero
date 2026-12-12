#include "../src/qwen4/gpu_engine.hpp"

#include <stdexcept>

int main() {
    qwen4::DraftBatch batch;
    auto check = [&](double cutoff, int expected) {
        if (batch.verify_count(cutoff) != expected)
            throw std::runtime_error("unexpected DFlash2 verification width");
    };
    check(0.25, 0);
    batch.probabilistic = true;
    batch.steps = {
        {7, 2, {6, 7}, {0.95, 0.05}},
        {8, 2, {8, 9}, {0.25, 0.75}},
        {4, 2, {3, 4}, {0.90, 0.10}},
        {5, 1, {5}, {1.0}},
    };
    check(0.0, 4);
    check(0.10, 4);
    check(0.25, 2);
    check(0.55, 1);
    batch.probabilistic = false;
    check(0.55, 4);
}
