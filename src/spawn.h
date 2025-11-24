#pragma once

#include <vector>
#include <array>
#include <random>

struct SpawnConfig
{
    std::array<float, 3> center{0.0f, 0.0f, 0.0f};
    float size = 0.8f;
    int particles_per_axis = 8;
    float jitter = 0.02f;
    int total_count = -1; // if >0, spawn exactly this many particles (stopping early)
};

inline void generate_spawn(const SpawnConfig& cfg, std::vector<float>& positions, std::vector<float>& velocities)
{
    int n = std::max(1, cfg.particles_per_axis);
    int total = cfg.total_count > 0 ? cfg.total_count : n * n * n;
    positions.resize(total * 4);
    velocities.resize(total * 4, 0.0f);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> jitter_dist(-cfg.jitter, cfg.jitter);
    int idx = 0;
    for (int x = 0; x < n; ++x)
    {
        for (int y = 0; y < n; ++y)
        {
            for (int z = 0; z < n; ++z)
            {
                float tx = (float)x / (n - 1);
                float ty = (float)y / (n - 1);
                float tz = (float)z / (n - 1);
                float px = (tx - 0.5f) * cfg.size + cfg.center[0] + jitter_dist(rng);
                float py = (ty - 0.5f) * cfg.size + cfg.center[1] + jitter_dist(rng);
                float pz = (tz - 0.5f) * cfg.size + cfg.center[2] + jitter_dist(rng);
                positions[idx * 4 + 0] = px;
                positions[idx * 4 + 1] = py;
                positions[idx * 4 + 2] = pz;
                positions[idx * 4 + 3] = 1.0f;
                velocities[idx * 4 + 0] = 0.0f;
                velocities[idx * 4 + 1] = 0.0f;
                velocities[idx * 4 + 2] = 0.0f;
                velocities[idx * 4 + 3] = 0.0f;
                idx++;
                if (idx >= total) return;
            }
        }
    }
}
