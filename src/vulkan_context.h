#pragma once

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include "spawn.h"
#include <optional>
#include <vector>
#include <array>
#include <string>
#include <vulkan/vulkan.h>

struct ImDrawData;
struct QueueFamilyIndices
{
    std::optional<uint32_t> graphics_family;
    std::optional<uint32_t> present_family;

    bool is_complete() const { return graphics_family.has_value() && present_family.has_value(); }
};

struct SwapchainSupportDetails
{
    VkSurfaceCapabilitiesKHR capabilities{};
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> present_modes;
};

class ImGuiLayer;
class VulkanContext
{
public:
    VulkanContext() = default;
    ~VulkanContext() = default;

    bool init(SDL_Window* window);
    void draw_frame(const VkClearColorValue& clear_color, float delta_time, struct ImDrawData* imgui_draw = nullptr, float real_delta_time = -1.0f, bool log_this_frame = true);
    void wait_idle();
    void cleanup();
    void on_resize(uint32_t width, uint32_t height);
    bool init_imgui(SDL_Window* window);
    void reset_simulation();
    bool respawn_particles(bool force_recreate = false);
    void set_debug_log_particles(bool enabled) { debug_log_particles_ = enabled; }
    void start_debug_log(const std::string& path, float duration_seconds);
    // Spawn controls
    int& spawn_particles_per_axis() { return spawn_config_.particles_per_axis; }
    float& spawn_size() { return spawn_config_.size; }
    float& spawn_jitter() { return spawn_config_.jitter; }
    std::array<float, 3>& spawn_center() { return spawn_config_.center; }
    int& spawn_total_override() { return spawn_config_.total_count; }
    // Sim parameter accessors (for UI)
    float& sim_smoothing_radius() { return sim_smoothing_radius_; }
    float& sim_target_density() { return sim_target_density_; }
    float& sim_pressure_mul() { return sim_pressure_mul_; }
    float& sim_near_pressure_mul() { return sim_near_pressure_mul_; }
    float& sim_viscosity_strength() { return sim_viscosity_strength_; }
    float& sim_collision_damping() { return sim_collision_damping_; }
    float& sim_gravity() { return sim_gravity_; }
    float& sim_bounds() { return sim_bounds_; }
    float& sim_max_speed() { return sim_max_speed_; }
    float& sim_time_scale() { return sim_time_scale_; }
    uint32_t swapchain_image_count() const { return static_cast<uint32_t>(swapchain_images_.size()); }
    VkRenderPass render_pass() const { return render_pass_; }
    VkFormat swapchain_image_format() const { return swapchain_image_format_; }
    VkCommandPool command_pool() const { return command_pool_; }
    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue graphics_queue() const { return graphics_queue_; }
    uint32_t graphics_queue_family_index() const { return graphics_queue_family_index_; }
    bool imgui_initialized() const { return imgui_initialized_; }
    VkExtent2D swapchain_extent() const { return swapchain_extent_; }
    uint32_t particle_count() const { return particle_count_; }
    void set_camera(const float* view_proj_4x4, const std::array<float, 3>& cam_right, const std::array<float, 3>& cam_up, float point_scale);
    void set_imgui_layer(ImGuiLayer* layer) { imgui_layer_ptr_ = layer; }
    void set_imgui_active(bool active) { imgui_initialized_ = active; }
    void animate_particles(float time_seconds);

private:
    // Init helpers
    bool create_instance();
    bool create_surface();
    bool pick_physical_device();
    bool create_logical_device();
    bool create_swapchain();
    bool create_image_views();
    bool create_render_pass();
    bool create_graphics_pipeline();
    bool create_compute_pipeline();
    bool create_hash_pipeline();
    bool create_count_sort_pipeline();
    bool create_scan_pipeline();
    bool create_reorder_pipeline();
    bool create_reorder_vel_pipeline();
    bool create_copyback_vel_pipeline();
    bool create_density_pipeline();
    bool create_pressure_pipeline();
    bool create_external_pipeline();
    bool create_viscosity_pipeline();
    bool create_integrate_pipeline();
    bool create_framebuffers();
    bool create_command_pool();
    bool create_command_buffers();
    bool create_sync_objects();
    void destroy_pipeline();
    bool create_descriptor_set_layout();
    bool create_particle_resources();
    bool create_descriptor_pool_and_set();
    bool create_sort_descriptor_sets();
    bool create_quad_vertex_buffer();
    bool create_particle_buffer(uint32_t count);
    bool create_velocity_buffer(uint32_t count);
    bool create_hash_buffer(uint32_t count);
    bool create_sort_buffers(uint32_t count);
    bool create_reorder_buffers(uint32_t count);
    void destroy_particle_resources();
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags properties) const;
    void destroy_imgui();

    // Swapchain maintenance
    void recreate_swapchain();
    void cleanup_swapchain();

    // Utils
    QueueFamilyIndices find_queue_families(VkPhysicalDevice device) const;
    bool check_device_extension_support(VkPhysicalDevice device) const;
    SwapchainSupportDetails query_swapchain_support(VkPhysicalDevice device) const;
    VkSurfaceFormatKHR choose_swap_surface_format(const std::vector<VkSurfaceFormatKHR>& available) const;
    VkPresentModeKHR choose_present_mode(const std::vector<VkPresentModeKHR>& available) const;
    VkExtent2D choose_swap_extent(const VkSurfaceCapabilitiesKHR& capabilities) const;
    void record_command_buffer(VkCommandBuffer buffer, uint32_t image_index, const VkClearColorValue& clear_color, float delta_time, struct ImDrawData* imgui_draw);

    SDL_Window* window_ = nullptr;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VkQueue present_queue_ = VK_NULL_HANDLE;
    uint32_t graphics_queue_family_index_ = 0;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchain_image_format_{};
    VkExtent2D swapchain_extent_{};
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_image_views_;
    VkRenderPass render_pass_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline graphics_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout compute_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline compute_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout count_sort_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline count_sort_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout scan_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline scan_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout hash_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline hash_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout reorder_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline reorder_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout reorder_vel_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline reorder_vel_pipeline_ = VK_NULL_HANDLE;
    VkPipeline copyback_vel_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout density_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline density_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout pressure_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pressure_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout external_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline external_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout viscosity_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline viscosity_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout integrate_pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline integrate_pipeline_ = VK_NULL_HANDLE;

    // Sim parameters
    float sim_smoothing_radius_ = 0.2f;
    float sim_target_density_ = 630.0f;
    float sim_pressure_mul_ = 288.0f;
    float sim_near_pressure_mul_ = 2.15f;
    float sim_viscosity_strength_ = 0.0f;
    float sim_collision_damping_ = 0.95f;
    float sim_gravity_ = -10.0f;
    float sim_bounds_ = 1.5f;
    float sim_max_speed_ = 2.0f;
    float sim_time_scale_ = 1.0f;

    struct alignas(16) CameraParams
    {
        float view_proj[16];
        std::array<float, 3> cam_right;
        float point_scale;
        std::array<float, 3> cam_up;
        float _pad = 0.0f; // keep 16-byte alignment
    } camera_params_ = {
        // view_proj (identity)
        {1, 0, 0, 0,
         0, 1, 0, 0,
         0, 0, 1, 0,
         0, 0, 0, 1},
        {1.0f, 0.0f, 0.0f},
        0.015f,
        {0.0f, 1.0f, 0.0f},
        0.0f
    };

    // Accessors for ImGui
    VkDescriptorSetLayout descriptor_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout count_sort_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout scan_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout hash_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout reorder_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout reorder_vel_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout density_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pressure_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set_ = VK_NULL_HANDLE;      // for graphics (reordered)
    VkDescriptorSet descriptor_set_sim_ = VK_NULL_HANDLE;  // for simulation (canonical)
    VkDescriptorSet count_sort_set_ = VK_NULL_HANDLE;
    VkDescriptorSet scan_set_ = VK_NULL_HANDLE;
    VkDescriptorSet hash_set_ = VK_NULL_HANDLE;
    VkDescriptorSet reorder_set_ = VK_NULL_HANDLE;
    VkDescriptorSet reorder_vel_set_ = VK_NULL_HANDLE;
    VkDescriptorSet copyback_vel_set_ = VK_NULL_HANDLE;
    VkDescriptorSet density_set_ = VK_NULL_HANDLE;
    VkDescriptorSet pressure_set_ = VK_NULL_HANDLE;
    VkBuffer particle_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory particle_buffer_memory_ = VK_NULL_HANDLE;
    VkBuffer velocity_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory velocity_buffer_memory_ = VK_NULL_HANDLE;
    uint32_t bucket_count_ = 0;
    VkBuffer hash_keys_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory hash_keys_memory_ = VK_NULL_HANDLE;
    VkBuffer counts_buffer_ = VK_NULL_HANDLE;        // histogram
    VkDeviceMemory counts_memory_ = VK_NULL_HANDLE;
    VkBuffer offsets_buffer_ = VK_NULL_HANDLE;       // prefix sums (start offsets per key)
    VkDeviceMemory offsets_memory_ = VK_NULL_HANDLE;
    VkBuffer sorted_keys_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory sorted_keys_memory_ = VK_NULL_HANDLE;
    VkBuffer index_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory index_memory_ = VK_NULL_HANDLE;
    VkBuffer sorted_indices_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory sorted_indices_memory_ = VK_NULL_HANDLE;
    VkBuffer scan_group_sums_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory scan_group_sums_memory_ = VK_NULL_HANDLE;
    VkBuffer density_buffer_ = VK_NULL_HANDLE; // density, near-density
    VkDeviceMemory density_memory_ = VK_NULL_HANDLE;
    VkBuffer quad_vertex_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory quad_vertex_memory_ = VK_NULL_HANDLE;
    uint32_t particle_count_ = 512;
    std::vector<float> particle_base_; // xyz1 layout per particle
    VkBuffer reordered_positions_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory reordered_positions_memory_ = VK_NULL_HANDLE;
    VkBuffer reordered_velocities_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory reordered_velocities_memory_ = VK_NULL_HANDLE;
    SpawnConfig spawn_config_{};
    bool imgui_initialized_ = false;
    VkDescriptorPool imgui_pool_ = VK_NULL_HANDLE;
    ImGuiLayer* imgui_layer_ptr_ = nullptr;
    std::vector<VkFramebuffer> swapchain_framebuffers_;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> command_buffers_;
    bool debug_log_particles_ = false;
    bool debug_log_truncate_next_ = false;
    float debug_log_time_remaining_ = 0.0f;
    float debug_log_elapsed_ = 0.0f;
    std::string debug_log_path_ = "particle_debug.log";
    bool debug_log_buffers_ = true;

    VkSemaphore image_available_semaphore_ = VK_NULL_HANDLE;
    VkSemaphore render_finished_semaphore_ = VK_NULL_HANDLE;
    VkFence in_flight_fence_ = VK_NULL_HANDLE;

    bool framebuffer_resized_ = false;
};
