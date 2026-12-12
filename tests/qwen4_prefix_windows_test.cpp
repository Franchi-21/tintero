#include "../src/qwen4/prefix_windows.hpp"

#include <stdexcept>

int main() {
    using qwen4::prefix_window_plan;
    using Rows = std::vector<size_t>;
    Rows rows;
    for (size_t i = 1; i <= 15; ++i) rows.push_back(8192 * i);
    if (prefix_window_plan(rows, 3, true) != Rows{57344, 114688, 122880} ||
        prefix_window_plan(rows, 4, true) != Rows{57344, 90112, 114688, 122880} ||
        prefix_window_plan({40, 120, 160, 280, 320}, 3, true) != Rows{160, 280, 320})
        throw std::runtime_error("unexpected checkpoint positions");

    rows.clear();
    for (size_t n = 0; n <= 80; ++n) {
        for (size_t k = 0; k <= 16; ++k) {
            const size_t count = std::min(n, k);
            const auto tail = prefix_window_plan(rows, k, false);
            const auto spread = prefix_window_plan(rows, k, true);
            if (tail != Rows(rows.end() - count, rows.end()) || spread.size() != count ||
                !std::includes(rows.begin(), rows.end(), spread.begin(), spread.end()) ||
                !std::equal(tail.rbegin(), tail.rbegin() + std::min<size_t>(2, count), spread.rbegin()))
                throw std::runtime_error("invalid prefix plan");
        }
        rows.push_back((n + 1) * (n + 1));
    }
}
