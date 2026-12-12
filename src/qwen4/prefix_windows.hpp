#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace qwen4 {

// Input positions are strictly increasing. They include surviving checkpoints
// and the boundaries we will actually cross while reading the rest of the prompt.
inline std::vector<size_t> prefix_window_plan(const std::vector<size_t>& positions, size_t limit, bool spread,
                                              size_t device_boundary = 0) {
    // When the device already holds the last window, plan one more point
    // and leave that last state on the device. Preserve the tail-only policy.
    if (device_boundary && spread && limit >= 3 && !positions.empty() && positions.back() == device_boundary) {
        auto keep = prefix_window_plan(positions, limit + 1, spread);
        keep.pop_back();
        return keep;
    }
    if (positions.size() <= limit) return positions;
    if (!spread || limit <= 2) return {positions.end() - limit, positions.end()};

    // Keep the last two windows for short edits. Fill gaps by maximizing the
    // distance to the nearest retained position, including the start of the prompt.
    std::vector<size_t> keep(positions.end() - 2, positions.end());
    while (keep.size() < limit) {
        size_t left = 0, right = 0, best = 0, distance = 0;
        for (size_t pos : positions) {
            while (keep[right] < pos) left = keep[right++];
            const size_t gap = std::min(pos - left, keep[right] - pos);
            if (gap >= distance) {
                best = pos;
                distance = gap;
            }
        }
        keep.insert(std::lower_bound(keep.begin(), keep.end(), best), best);
    }
    return keep;
}

} // namespace qwen4
