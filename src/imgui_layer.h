#pragma once

#include <vulkan/vulkan.h>
#include <SDL3/SDL.h>

struct ImDrawData;
class VulkanContext;

class ImGuiLayer
{
public:
    ImGuiLayer() = default;
    ~ImGuiLayer() = default;

    bool init(SDL_Window* window, VulkanContext* vk);
    void new_frame();
    void render(ImDrawData* draw_data, VkCommandBuffer cmd);
    void on_swapchain_recreated();
    void on_swapchain_cleanup();
    void shutdown();
    bool initialized() const { return initialized_; }

private:
    bool initialized_ = false;
    bool renderer_ready_ = false;
    VulkanContext* vk_ = nullptr;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
};
