#include "imgui_layer.h"

#include "vulkan_context.h"

#include <imgui.h>
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_vulkan.h>
#include <vector>
#include <iostream>

bool ImGuiLayer::init(SDL_Window* window, VulkanContext* vk)
{
#if FLUID_HAS_IMGUI
    vk_ = vk;

    // Descriptor pool with generous counts for ImGui
    std::vector<VkDescriptorPoolSize> pool_sizes = {
        {VK_DESCRIPTOR_TYPE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000}
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool_info.maxSets = 1000 * static_cast<uint32_t>(pool_sizes.size());
    pool_info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    pool_info.pPoolSizes = pool_sizes.data();

    if (vkCreateDescriptorPool(vk_->device(), &pool_info, nullptr, &descriptor_pool_) != VK_SUCCESS)
    {
        std::cerr << "ImGui descriptor pool creation failed\n";
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();

    ImGui_ImplSDL3_InitForVulkan(window);

    ImGui_ImplVulkan_InitInfo info{};
    info.Instance = vk_->instance();
    info.PhysicalDevice = vk_->physical_device();
    info.Device = vk_->device();
    info.QueueFamily = vk_->graphics_queue_family_index();
    info.Queue = vk_->graphics_queue();
    info.PipelineCache = VK_NULL_HANDLE;
    info.DescriptorPool = descriptor_pool_;
    info.Subpass = 0;
    info.MinImageCount = vk_->swapchain_image_count();
    info.ImageCount = vk_->swapchain_image_count();
    info.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.RenderPass = vk_->render_pass();

    if (!ImGui_ImplVulkan_Init(&info))
    {
        std::cerr << "ImGui_ImplVulkan_Init failed\n";
        return false;
    }

    ImGui_ImplVulkan_CreateFontsTexture();

    initialized_ = true;
    renderer_ready_ = true;
    return true;
#else
    (void)window;
    (void)vk;
    return false;
#endif
}

void ImGuiLayer::new_frame()
{
#if FLUID_HAS_IMGUI
    if (!initialized_) return;
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
#endif
}

void ImGuiLayer::render(ImDrawData* draw_data, VkCommandBuffer cmd)
{
#if FLUID_HAS_IMGUI
    if (!initialized_ || !renderer_ready_ || !draw_data) return;
    ImGui_ImplVulkan_RenderDrawData(draw_data, cmd);
#else
    (void)draw_data; (void)cmd;
#endif
}

void ImGuiLayer::on_swapchain_recreated()
{
#if FLUID_HAS_IMGUI
    if (!initialized_) return;
    ImGui_ImplVulkan_SetMinImageCount(vk_->swapchain_image_count());
    ImGui_ImplVulkan_CreateFontsTexture();
    renderer_ready_ = true;
#endif
}

void ImGuiLayer::on_swapchain_cleanup()
{
#if FLUID_HAS_IMGUI
    renderer_ready_ = false;
#endif
}

void ImGuiLayer::shutdown()
{
#if FLUID_HAS_IMGUI
    if (!initialized_) return;
    renderer_ready_ = false;
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    if (descriptor_pool_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorPool(vk_->device(), descriptor_pool_, nullptr);
        descriptor_pool_ = VK_NULL_HANDLE;
    }
    initialized_ = false;
#endif
}
