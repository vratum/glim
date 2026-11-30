#pragma once

#include <cmath>

namespace glim {

// The requested interval must actually contain IMU samples. A distant sample
// on either side must never be treated as a measurement throughout a gap.
template <typename Samples, typename Stamp>
bool has_imu_coverage(const Samples& samples, Stamp stamp, double begin, double end, double max_gap) {
  if (!std::isfinite(begin) || !std::isfinite(end) || end <= begin || !(max_gap > 0.0)) {
    return false;
  }
  double previous = begin;
  unsigned count = 0;
  for (const auto& sample : samples) {
    const double time = stamp(sample);
    if (!std::isfinite(time)) return false;
    if (time <= begin) continue;
    if (time > end) break;
    if (time <= previous || time - previous > max_gap) return false;
    previous = time;
    ++count;
  }
  return count >= 2 && end - previous <= max_gap;
}

}  // namespace glim
