#pragma once

#include <SDL3/SDL.h>
#include <string>
#include <vector>
#include <memory>
#include <array>
#if FLUID_HAS_IMGUI
#include "imgui_layer.h"
#endif

struct AppSettings
{
    std::string app_name = "fluid-sim-vulkan";
    int width = 1280;
    int height = 720;
    bool enable_imgui = true;
    float fixed_delta = 1.0f / 300.0f;
    float max_delta = 1.0f / 120.0f;
    float target_fps = 120.0f; // 0 = uncapped
    std::string debug_log_path = "particle_debug.log";
    float debug_log_duration = 1.0f;
};

class VulkanContext;

class App
{
public:
    explicit App(AppSettings settings = {});
    ~App();

    bool init();
    void run();
    void shutdown();

private:
    bool init_sdl();
    bool init_vulkan();
    void handle_event(const SDL_Event& e);
    void pump_events();
    void frame();
    void update_camera(float real_dt, bool allow_keyboard, bool allow_mouse);

    AppSettings settings_;
    SDL_Window* window_ = nullptr;
    bool running_ = false;
    double last_time_seconds_ = 0.0;

    VulkanContext* vk_ = nullptr;
#if FLUID_HAS_IMGUI
    std::unique_ptr<ImGuiLayer> imgui_layer_;
#endif

    bool paused_ = false;
    bool step_once_ = false;
    float sim_time_accum_ = 0.0f;
    float target_fps_ = 120.0f;
    float debug_log_duration_sec_ = 1.0f;
    std::array<char, 256> debug_log_path_buf_{};
    // Camera
    std::array<float, 3> camera_pos_ = {0.0f, 0.25f, 2.5f};
    float camera_yaw_deg_ = -90.0f;
    float camera_pitch_deg_ = -10.0f;
    float camera_fov_deg_ = 60.0f;
    float camera_move_speed_ = 1.2f;
    float camera_mouse_sensitivity_ = 0.2f;
    float particle_point_scale_ = 0.02f;
    bool mouse_look_active_ = false;
    float pending_mouse_dx_ = 0.0f;
    float pending_mouse_dy_ = 0.0f;
    // Spawn density (particles per unit^3) to derive grid resolution instead of raw axis count.
    float spawn_density_ = 600.0f;
};
