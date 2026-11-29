// Replays the inputs recorded from the Python LeadTracker (cpp/data/reference.csv)
// through the C++ port and checks that every output matches.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "lead_tracker.hpp"

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "data/reference.csv";
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 2; }

    std::string line;
    std::getline(in, line);  // header
    int current_case = -1, cycles = 0, failures = 0;
    double max_err = 0.0;
    std::unique_ptr<acc::LeadTracker> tracker;

    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string f[8];
        for (auto& s : f) std::getline(ss, s, ',');
        const int c = std::stoi(f[0]);
        const double latency = std::stod(f[1]);
        if (c != current_case) {             // a new drive: a fresh tracker
            current_case = c;
            tracker = std::make_unique<acc::LeadTracker>(latency);
        }
        acc::Measurement m{std::stod(f[3]), std::nullopt};
        if (f[4] != "nan") m.lead_v = std::stod(f[4]);
        const auto est = tracker->update(std::stod(f[2]), m);
        const bool valid = f[5] == "1";
        ++cycles;
        if (valid != est.has_value()) { ++failures; continue; }
        if (!valid) continue;
        const double e = std::max(std::abs(est->gap - std::stod(f[6])),
                                  std::abs(est->lead_v - std::stod(f[7])));
        max_err = std::max(max_err, e);
        if (e > 1e-9) ++failures;
    }
    std::printf("%d cycles in %d drives, largest difference to Python %.3g, failures %d\n",
                cycles, current_case + 1, max_err, failures);
    return failures == 0 ? 0 : 1;
}
