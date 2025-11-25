#include "app.h"

#include "vulkan_context.h"
#include "imgui_layer.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <iostream>
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstdio>
#if FLUID_HAS_IMGUI
#include <imgui.h>
#include <backends/imgui_impl_sdl3.h>
#endif

namespace
{
struct Vec3
{
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 cross(const Vec3& a, const Vec3& b)
{
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

inline Vec3 normalize(const Vec3& v)
{
    float len = std::sqrt(dot(v, v));
    if (len < 1e-6f) return {0.0f, 0.0f, 0.0f};
    float inv = 1.0f / len;
    return {v.x * inv, v.y * inv, v.z * inv};
}

struct Mat4
{
    float m[16]{};
};

Mat4 identity()
{
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

Mat4 perspective(float fov_deg, float aspect, float z_near, float z_far)
{
    float fov_rad = fov_deg * 0.01745329251f;
    float f = 1.0f / std::tan(fov_rad * 0.5f);
    Mat4 r{};
    r.m[0] = f / std::max(aspect, 0.0001f);
    r.m[5] = f;
    r.m[10] = z_far / (z_near - z_far);
    r.m[11] = -1.0f;
    r.m[14] = (z_far * z_near) / (z_near - z_far);
    // Vulkan clips Y upward; flip to account for origin-at-top window coords
    r.m[5] *= -1.0f;
    return r;
}

Mat4 look_at(const Vec3& eye, const Vec3& center, const Vec3& up)
{
    Vec3 f = normalize(center - eye);
    Vec3 s = normalize(cross(f, up));
    Vec3 u = cross(s, f);

    Mat4 r = identity();
    r.m[0] = s.x; r.m[4] = s.y; r.m[8] = s.z;
    r.m[1] = u.x; r.m[5] = u.y; r.m[9] = u.z;
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;
    r.m[12] = -dot(s, eye);
    r.m[13] = -dot(u, eye);
    r.m[14] = dot(f, eye);
    return r;
}

Mat4 mul(const Mat4& a, const Mat4& b)
{
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
    {
        for (int row = 0; row < 4; ++row)
        {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b.m[c * 4 + 0] +
                a.m[1 * 4 + row] * b.m[c * 4 + 1] +
                a.m[2 * 4 + row] * b.m[c * 4 + 2] +
                a.m[3 * 4 + row] * b.m[c * 4 + 3];
        }
    }
    return r;
}
}

App::App(AppSettings settings) : settings_(std::move(settings))
{
    target_fps_ = settings_.target_fps;
    debug_log_duration_sec_ = settings_.debug_log_duration;
    std::snprintf(debug_log_path_buf_.data(), debug_log_path_buf_.size(), "%s", settings_.debug_log_path.c_str());
}

App::~App()
{
    shutdown();
}

bool App::init()
{
    if (!init_sdl())
    {
        std::cerr << "Failed to init SDL\n";
        return false;
    }

    if (!init_vulkan())
    {
        std::cerr << "Failed to init Vulkan\n";
        return false;
    }
    last_time_seconds_ = SDL_GetTicks() / 1000.0;

#if FLUID_HAS_IMGUI
    imgui_layer_ = std::make_unique<ImGuiLayer>();
    if (!imgui_layer_->init(window_, vk_))
    {
        std::cerr << "Failed to init ImGui\n";
    }
    vk_->set_imgui_layer(imgui_layer_.get());
    vk_->set_imgui_active(imgui_layer_->initialized());
#endif

    running_ = true;
    return true;
}

bool App::init_sdl()
{
    // SDL3 returns bool (true on success, false on failure).
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS))
    {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return false;
    }

    int num_drivers = SDL_GetNumVideoDrivers();
    if (num_drivers <= 0)
    {
        std::cerr << "SDL reports no compiled-in video drivers.\n";
    }
    else
    {
        std::cerr << "SDL video drivers:";
        for (int i = 0; i < num_drivers; ++i)
        {
            std::cerr << " " << SDL_GetVideoDriver(i);
        }
        std::cerr << "\n";
        std::cerr << "SDL_WasInit(SDL_INIT_VIDEO)=" << ((SDL_WasInit(SDL_INIT_VIDEO) & SDL_INIT_VIDEO) ? "yes" : "no") << "\n";
        std::cerr << "SDL_GetError (after init): " << SDL_GetError() << "\n";
    }

    if ((SDL_WasInit(SDL_INIT_VIDEO) & SDL_INIT_VIDEO) == 0)
    {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
        {
            std::cerr << "SDL_InitSubSystem(SDL_INIT_VIDEO) failed: " << SDL_GetError() << "\n";
            return false;
        }
    }

    window_ = SDL_CreateWindow(settings_.app_name.c_str(), settings_.width, settings_.height, SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);
    if (!window_)
    {
        const char* driver = SDL_GetCurrentVideoDriver();
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError();
        if (!driver) std::cerr << " (no active video driver; ensure DISPLAY is set or try SDL_VIDEODRIVER=wayland/x11/offscreen)";
        else std::cerr << " (current driver: " << driver << ")";
        std::cerr << "\n";
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        return false;
    }
    else
    {
        const char* driver = SDL_GetCurrentVideoDriver();
        std::cerr << "SDL using video driver: " << (driver ? driver : "(none)") << "\n";
    }

    return true;
}

bool App::init_vulkan()
{
    vk_ = new VulkanContext();
    if (!vk_->init(window_))
    {
        return false;
    }
    return true;
}

void App::run()
{
    while (running_)
    {
        pump_events();
        frame();
    }
}

void App::shutdown()
{
    running_ = false;
    if (mouse_look_active_)
    {
        SDL_SetWindowRelativeMouseMode(window_, SDL_FALSE);
        mouse_look_active_ = false;
    }
#if FLUID_HAS_IMGUI
    if (imgui_layer_)
    {
        imgui_layer_->shutdown();
    }
#endif
    if (vk_)
    {
        vk_->wait_idle();
        vk_->cleanup();
        delete vk_;
        vk_ = nullptr;
    }

    if (window_)
    {
        SDL_DestroyWindow(window_);
        window_ = nullptr;
    }
    SDL_Quit();
}

void App::handle_event(const SDL_Event& e)
{
#if FLUID_HAS_IMGUI
    if (imgui_layer_ && imgui_layer_->initialized())
    {
        ImGui_ImplSDL3_ProcessEvent(&e);
    }
#endif

    switch (e.type)
    {
    case SDL_EVENT_QUIT:
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        running_ = false;
        break;
    case SDL_EVENT_WINDOW_RESIZED:
        if (vk_)
        {
            vk_->on_resize(static_cast<uint32_t>(e.window.data1), static_cast<uint32_t>(e.window.data2));
        }
        break;
    case SDL_EVENT_KEY_DOWN:
        switch (e.key.key)
        {
        case SDLK_ESCAPE: running_ = false; break;
        case SDLK_SPACE: paused_ = !paused_; break;
        case SDLK_RIGHT: step_once_ = true; break;
        case SDLK_r: if (vk_) vk_->reset_simulation(); break;
        default: break;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (e.button.button == SDL_BUTTON_RIGHT && !mouse_look_active_)
        {
#if FLUID_HAS_IMGUI
            if (imgui_layer_ && imgui_layer_->initialized())
            {
                auto& io = ImGui::GetIO();
                if (io.WantCaptureMouse) break;
            }
#endif
            mouse_look_active_ = true;
            SDL_SetWindowRelativeMouseMode(window_, SDL_TRUE);
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (e.button.button == SDL_BUTTON_RIGHT && mouse_look_active_)
        {
            mouse_look_active_ = false;
            SDL_SetWindowRelativeMouseMode(window_, SDL_FALSE);
            pending_mouse_dx_ = pending_mouse_dy_ = 0.0f;
        }
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (mouse_look_active_)
        {
            pending_mouse_dx_ += static_cast<float>(e.motion.xrel);
            pending_mouse_dy_ += static_cast<float>(e.motion.yrel);
        }
        break;
    default:
        break;
    }
}

void App::pump_events()
{
    SDL_Event e;
    while (SDL_PollEvent(&e))
    {
        handle_event(e);
    }
}

void App::update_camera(float real_dt, bool allow_keyboard, bool allow_mouse)
{
    if (!vk_) return;

    Vec3 pos{camera_pos_[0], camera_pos_[1], camera_pos_[2]};
    const Vec3 world_up{0.0f, 1.0f, 0.0f};
    const float deg_to_rad = 0.01745329251f;

    if (mouse_look_active_ && allow_mouse)
    {
        camera_yaw_deg_ += pending_mouse_dx_ * camera_mouse_sensitivity_;
        camera_pitch_deg_ -= pending_mouse_dy_ * camera_mouse_sensitivity_;
        camera_pitch_deg_ = std::clamp(camera_pitch_deg_, -89.0f, 89.0f);
    }
    pending_mouse_dx_ = pending_mouse_dy_ = 0.0f;

    float yaw_rad = camera_yaw_deg_ * deg_to_rad;
    float pitch_rad = camera_pitch_deg_ * deg_to_rad;
    Vec3 forward{
        std::cos(yaw_rad) * std::cos(pitch_rad),
        std::sin(pitch_rad),
        std::sin(yaw_rad) * std::cos(pitch_rad)};
    forward = normalize(forward);
    Vec3 right = normalize(cross(forward, world_up));
    Vec3 up = normalize(cross(right, forward));

    if (allow_keyboard)
    {
        const bool* keys = SDL_GetKeyboardState(nullptr);
        float speed = camera_move_speed_;
        if (keys[SDL_SCANCODE_LSHIFT]) speed *= 3.0f;
        float step = speed * real_dt;
        if (keys[SDL_SCANCODE_W]) pos = pos + forward * step;
        if (keys[SDL_SCANCODE_S]) pos = pos - forward * step;
        if (keys[SDL_SCANCODE_A]) pos = pos - right * step;
        if (keys[SDL_SCANCODE_D]) pos = pos + right * step;
        if (keys[SDL_SCANCODE_Q]) pos = pos - world_up * step;
        if (keys[SDL_SCANCODE_E]) pos = pos + world_up * step;
    }

    camera_pos_ = {pos.x, pos.y, pos.z};

    // Recompute basis in case yaw/pitch changed
    yaw_rad = camera_yaw_deg_ * deg_to_rad;
    pitch_rad = camera_pitch_deg_ * deg_to_rad;
    forward = normalize(Vec3{
        std::cos(yaw_rad) * std::cos(pitch_rad),
        std::sin(pitch_rad),
        std::sin(yaw_rad) * std::cos(pitch_rad)});
    right = normalize(cross(forward, world_up));
    up = normalize(cross(right, forward));

    VkExtent2D extent = vk_->swapchain_extent();
    float aspect = (extent.height > 0) ? (static_cast<float>(extent.width) / static_cast<float>(extent.height)) : (16.0f / 9.0f);
    Mat4 proj = perspective(camera_fov_deg_, aspect, 0.05f, 50.0f);
    Mat4 view = look_at(pos, pos + forward, world_up);
    Mat4 view_proj = mul(proj, view);

    vk_->set_camera(view_proj.m, {right.x, right.y, right.z}, {up.x, up.y, up.z}, particle_point_scale_);
}

void App::frame()
{
    if (!vk_) return;
    double frame_start = SDL_GetTicks() / 1000.0;
    double now = frame_start;
    float real_dt = static_cast<float>(now - last_time_seconds_);
    real_dt = std::min(real_dt, settings_.max_delta);
    last_time_seconds_ = now;
    float fixed_dt = settings_.fixed_delta;
    float sim_dt = fixed_dt;
    VkClearColorValue clear_color = {{0.05f, 0.07f, 0.12f, 1.0f}};
    bool allow_keyboard = true;
    bool allow_mouse = true;
    // Fixed accumulator independent of render FPS
    sim_time_accum_ += real_dt;
    // Avoid unbounded catch-up; keep at most 50 ms
    sim_time_accum_ = std::min(sim_time_accum_, 0.05f);
    int steps = 0;
    if (paused_)
    {
        sim_time_accum_ = 0.0f;
        steps = step_once_ ? 1 : 0;
    }
    else
    {
        steps = static_cast<int>(sim_time_accum_ / fixed_dt);
        sim_time_accum_ -= steps * fixed_dt;
    }
    // Always render at least once for UI
#if FLUID_HAS_IMGUI
    ImDrawData* draw_data = nullptr;
    if (imgui_layer_ && imgui_layer_->initialized())
    {
        imgui_layer_->new_frame();
        // Basic overlay
        ImGui::Begin("Stats");
        ImGui::Text("Particles: %u", vk_->particle_count());
        ImGui::Text("Swapchain: %u x %u", vk_->swapchain_extent().width, vk_->swapchain_extent().height);
        ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
        ImGui::SliderFloat("Target FPS (0 = uncapped)", &target_fps_, 0.0f, 600.0f, target_fps_ < 1.0f ? "Uncapped" : "%.0f");
        ImGui::Checkbox("Paused", &paused_);
        if (ImGui::Button("Step"))
        {
            step_once_ = true;
        }
        if (ImGui::Button("Reset"))
        {
            vk_->reset_simulation();
        }

        ImGui::SeparatorText("Spawn");
        auto compute_axis_from_density = [&](float density) {
            float size = std::max(0.05f, vk_->spawn_size());
            float volume = size * size * size;
            float target_particles = std::max(1.0f, density * volume);
            return std::max(1, static_cast<int>(std::round(std::cbrt(target_particles))));
        };

        bool density_changed = ImGui::SliderFloat("Spawn density (particles / unit^3)", &spawn_density_, 50.0f, 1500.0f, "%.0f");
        bool size_changed = ImGui::SliderFloat("Spawn Size", &vk_->spawn_size(), 0.2f, 2.5f);
        int derived_axis = compute_axis_from_density(spawn_density_);
        if (vk_->spawn_total_override() < 0 && (density_changed || size_changed || vk_->spawn_particles_per_axis() != derived_axis))
        {
            vk_->spawn_particles_per_axis() = derived_axis;
            vk_->spawn_total_override() = -1; // use density-derived grid count
        }
        int axis = vk_->spawn_particles_per_axis();
        uint32_t total = vk_->spawn_total_override() > 0 ? static_cast<uint32_t>(vk_->spawn_total_override()) : axis * axis * axis;
        ImGui::Text("Particles per axis (derived): %d", axis);
        ImGui::Text("Total: %u", total);
        ImGui::SliderFloat("Spawn Jitter", &vk_->spawn_jitter(), 0.0f, 0.2f);
        auto& center = vk_->spawn_center();
        float center_arr[3] = {center[0], center[1], center[2]};
        if (ImGui::InputFloat3("Spawn Center", center_arr, "%.2f"))
        {
            center[0] = center_arr[0];
            center[1] = center_arr[1];
            center[2] = center_arr[2];
        }
        if (ImGui::Button("Respawn"))
        {
            vk_->spawn_total_override() = -1;
            vk_->spawn_particles_per_axis() = compute_axis_from_density(spawn_density_);
            vk_->respawn_particles();
        }
        if (ImGui::Button("Debug: 2 particles"))
        {
            vk_->spawn_total_override() = 2;
            vk_->spawn_particles_per_axis() = 2;
            vk_->respawn_particles(true);
            std::string path(debug_log_path_buf_.data());
            vk_->start_debug_log(path, debug_log_duration_sec_);
        }
        ImGui::InputText("Debug log file", debug_log_path_buf_.data(), debug_log_path_buf_.size());
        ImGui::SliderFloat("Debug log duration (s)", &debug_log_duration_sec_, 0.1f, 5.0f);

        ImGui::SeparatorText("Simulation");
        ImGui::SliderFloat("Smoothing Radius", &vk_->sim_smoothing_radius(), 0.05f, 0.4f);
        ImGui::SliderFloat("Target Density", &vk_->sim_target_density(), 200.0f, 1200.0f);
        ImGui::SliderFloat("Pressure Mult", &vk_->sim_pressure_mul(), 50.0f, 600.0f);
        ImGui::SliderFloat("Near Pressure Mult", &vk_->sim_near_pressure_mul(), 0.0f, 4.0f);
        ImGui::SliderFloat("Viscosity", &vk_->sim_viscosity_strength(), 0.0f, 2.0f);
        ImGui::SliderFloat("Collision Damping", &vk_->sim_collision_damping(), 0.0f, 1.0f);
        ImGui::SliderFloat("Gravity", &vk_->sim_gravity(), -30.0f, 0.0f);
        ImGui::SliderFloat("Bounds", &vk_->sim_bounds(), 0.5f, 3.0f);
        ImGui::SliderFloat("Max Speed", &vk_->sim_max_speed(), 0.1f, 20.0f);
        ImGui::SliderFloat("Time Scale", &vk_->sim_time_scale(), 0.1f, 2.0f);
        ImGui::SliderFloat("Fixed dt", &settings_.fixed_delta, 1.0f / 960.0f, 1.0f / 120.0f);

        ImGui::SeparatorText("Camera");
        ImGui::SliderFloat("Camera speed", &camera_move_speed_, 0.2f, 10.0f);
        ImGui::SliderFloat("Mouse sensitivity", &camera_mouse_sensitivity_, 0.05f, 1.0f);
        ImGui::SliderFloat("Camera FOV", &camera_fov_deg_, 30.0f, 100.0f);
        ImGui::SliderFloat("Particle size", &particle_point_scale_, 0.005f, 0.05f);
        float cam_pos[3] = {camera_pos_[0], camera_pos_[1], camera_pos_[2]};
        if (ImGui::InputFloat3("Cam Position", cam_pos, "%.2f"))
        {
            camera_pos_ = {cam_pos[0], cam_pos[1], cam_pos[2]};
        }
        ImGui::Text("Yaw/Pitch: %.1f / %.1f", camera_yaw_deg_, camera_pitch_deg_);
        ImGui::End();
        ImGui::Render();
        draw_data = ImGui::GetDrawData();
        auto& io = ImGui::GetIO();
        allow_keyboard = !io.WantCaptureKeyboard;
        allow_mouse = !io.WantCaptureMouse;
    }
    update_camera(real_dt, allow_keyboard, allow_mouse);
    float scaled_dt = sim_dt * vk_->sim_time_scale();
    if (steps == 0)
    {
        vk_->draw_frame(clear_color, 0.0f, draw_data, real_dt, true);
    }
    else
    {
        for (int i = 0; i < steps; ++i)
        {
            bool log_this = (i == steps - 1);
            float log_dt = log_this ? real_dt : -1.0f;
            vk_->draw_frame(clear_color, scaled_dt, draw_data, log_dt, log_this);
        }
    }
    step_once_ = false;
#else
    update_camera(real_dt, true, true);
    float scaled_dt = sim_dt * vk_->sim_time_scale();
    if (steps == 0)
    {
        vk_->draw_frame(clear_color, 0.0f, nullptr, real_dt, true);
    }
    else
    {
        for (int i = 0; i < steps; ++i)
        {
            bool log_this = (i == steps - 1);
            float log_dt = log_this ? real_dt : -1.0f;
            vk_->draw_frame(clear_color, scaled_dt, nullptr, log_dt, log_this);
        }
    }
    step_once_ = false;
#endif

    // Simple frame cap
    if (target_fps_ > 0.0f)
    {
        float target_dt = 1.0f / target_fps_;
        float elapsed = static_cast<float>((SDL_GetTicks() / 1000.0) - frame_start);
        if (elapsed < target_dt)
        {
            SDL_Delay(static_cast<uint32_t>((target_dt - elapsed) * 1000.0f));
        }
    }
}
