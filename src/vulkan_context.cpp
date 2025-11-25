#include "vulkan_context.h"
#include "imgui_layer.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>
#include <filesystem>
#include <cmath>
#include <cstring>
#include <iomanip>

#if FLUID_HAS_IMGUI
#include <imgui.h>
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_vulkan.h>
#endif
#include "spawn.h"

namespace
{
const std::vector<const char*> kDeviceExtensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

std::vector<char> read_file(const std::string& filename)
{
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file)
    {
        return {};
    }
    size_t file_size = static_cast<size_t>(file.tellg());
    std::vector<char> buffer(file_size);
    file.seekg(0);
    file.read(buffer.data(), file_size);
    return buffer;
}
}

bool VulkanContext::init(SDL_Window* window)
{
    window_ = window;
    if (!create_instance()) return false;
    if (!create_surface()) return false;
    if (!pick_physical_device()) return false;
    if (!create_logical_device()) return false;
    if (!create_swapchain()) return false;
    if (!create_image_views()) return false;
    if (!create_render_pass()) return false;
    if (!create_descriptor_set_layout()) return false;
    if (!create_particle_resources()) return false;
    if (!create_graphics_pipeline()) return false;
    if (!create_compute_pipeline()) return false;
    if (!create_hash_pipeline()) return false;
    if (!create_count_sort_pipeline()) return false;
    if (!create_scan_pipeline()) return false;
    if (!create_reorder_pipeline()) return false;
    if (!create_reorder_vel_pipeline()) return false;
    if (!create_density_pipeline()) return false;
    if (!create_pressure_pipeline()) return false;
    if (!create_external_pipeline()) return false;
    if (!create_viscosity_pipeline()) return false;
    if (!create_integrate_pipeline()) return false;
    if (!create_copyback_vel_pipeline()) return false;
    if (!create_framebuffers()) return false;
    if (!create_command_pool()) return false;
    if (!create_command_buffers()) return false;
    if (!create_sync_objects()) return false;
    return true;
}

void VulkanContext::wait_idle()
{
    if (device_ != VK_NULL_HANDLE)
    {
        vkDeviceWaitIdle(device_);
    }
}

void VulkanContext::start_debug_log(const std::string& path, float duration_seconds)
{
    debug_log_particles_ = true;
    debug_log_time_remaining_ = std::max(0.0f, duration_seconds);
    debug_log_elapsed_ = 0.0f;
    debug_log_path_ = path;
    debug_log_truncate_next_ = true;
}

void VulkanContext::cleanup()
{
    cleanup_swapchain();
    destroy_particle_resources();
    destroy_imgui();

    if (command_pool_ != VK_NULL_HANDLE && !command_buffers_.empty())
    {
        vkFreeCommandBuffers(device_, command_pool_, static_cast<uint32_t>(command_buffers_.size()), command_buffers_.data());
        command_buffers_.clear();
    }

    if (command_pool_ != VK_NULL_HANDLE)
    {
        vkDestroyCommandPool(device_, command_pool_, nullptr);
        command_pool_ = VK_NULL_HANDLE;
    }

    if (image_available_semaphore_ != VK_NULL_HANDLE)
    {
        vkDestroySemaphore(device_, image_available_semaphore_, nullptr);
        image_available_semaphore_ = VK_NULL_HANDLE;
    }
    if (render_finished_semaphore_ != VK_NULL_HANDLE)
    {
        vkDestroySemaphore(device_, render_finished_semaphore_, nullptr);
        render_finished_semaphore_ = VK_NULL_HANDLE;
    }
    if (in_flight_fence_ != VK_NULL_HANDLE)
    {
        vkDestroyFence(device_, in_flight_fence_, nullptr);
        in_flight_fence_ = VK_NULL_HANDLE;
    }

    if (device_ != VK_NULL_HANDLE)
    {
        if (reorder_pipeline_ != VK_NULL_HANDLE)
        {
            vkDestroyPipeline(device_, reorder_pipeline_, nullptr);
            reorder_pipeline_ = VK_NULL_HANDLE;
        }
        if (reorder_pipeline_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(device_, reorder_pipeline_layout_, nullptr);
            reorder_pipeline_layout_ = VK_NULL_HANDLE;
        }
        if (reorder_vel_pipeline_ != VK_NULL_HANDLE)
        {
            vkDestroyPipeline(device_, reorder_vel_pipeline_, nullptr);
            reorder_vel_pipeline_ = VK_NULL_HANDLE;
        }
        if (copyback_vel_pipeline_ != VK_NULL_HANDLE)
        {
            vkDestroyPipeline(device_, copyback_vel_pipeline_, nullptr);
            copyback_vel_pipeline_ = VK_NULL_HANDLE;
        }
        if (reorder_vel_pipeline_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(device_, reorder_vel_pipeline_layout_, nullptr);
            reorder_vel_pipeline_layout_ = VK_NULL_HANDLE;
        }
        if (count_sort_set_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(device_, count_sort_set_layout_, nullptr);
            count_sort_set_layout_ = VK_NULL_HANDLE;
        }
        if (scan_set_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(device_, scan_set_layout_, nullptr);
            scan_set_layout_ = VK_NULL_HANDLE;
        }
        if (hash_set_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(device_, hash_set_layout_, nullptr);
            hash_set_layout_ = VK_NULL_HANDLE;
        }
    if (reorder_set_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(device_, reorder_set_layout_, nullptr);
        reorder_set_layout_ = VK_NULL_HANDLE;
    }
    if (reorder_vel_set_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(device_, reorder_vel_set_layout_, nullptr);
        reorder_vel_set_layout_ = VK_NULL_HANDLE;
    }
    if (density_set_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(device_, density_set_layout_, nullptr);
        density_set_layout_ = VK_NULL_HANDLE;
    }
    if (pressure_set_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(device_, pressure_set_layout_, nullptr);
        pressure_set_layout_ = VK_NULL_HANDLE;
    }

        if (device_ != VK_NULL_HANDLE)
        {
            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
    }

    if (surface_ != VK_NULL_HANDLE)
    {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE)
    {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

void VulkanContext::on_resize(uint32_t /*width*/, uint32_t /*height*/)
{
    framebuffer_resized_ = true;
}

bool VulkanContext::create_instance()
{
    Uint32 sdl_ext_count = 0;
    const char* const* sdl_extensions = SDL_Vulkan_GetInstanceExtensions(&sdl_ext_count);
    if (!sdl_extensions || sdl_ext_count == 0)
    {
        std::cerr << "SDL_Vulkan_GetInstanceExtensions failed: " << SDL_GetError() << "\n";
        return false;
    }

    std::vector<const char*> extensions(sdl_extensions, sdl_extensions + sdl_ext_count);

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "fluid-sim-vulkan";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName = "fluid-sim-vulkan";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.pApplicationInfo = &app_info;
    create_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    create_info.ppEnabledExtensionNames = extensions.data();

    if (vkCreateInstance(&create_info, nullptr, &instance_) != VK_SUCCESS)
    {
        std::cerr << "vkCreateInstance failed\n";
        return false;
    }
    return true;
}

bool VulkanContext::create_surface()
{
    if (!SDL_Vulkan_CreateSurface(window_, instance_, nullptr, &surface_))
    {
        std::cerr << "SDL_Vulkan_CreateSurface failed: " << SDL_GetError() << "\n";
        return false;
    }
    return true;
}

QueueFamilyIndices VulkanContext::find_queue_families(VkPhysicalDevice device) const
{
    QueueFamilyIndices indices;

    uint32_t queue_family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queue_family_count, nullptr);

    std::vector<VkQueueFamilyProperties> families(queue_family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queue_family_count, families.data());

    for (uint32_t i = 0; i < queue_family_count; ++i)
    {
        if (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
        {
            indices.graphics_family = i;
        }

        VkBool32 present_support = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface_, &present_support);
        if (present_support)
        {
            indices.present_family = i;
        }

        if (indices.is_complete())
        {
            break;
        }
    }

    return indices;
}

bool VulkanContext::check_device_extension_support(VkPhysicalDevice device) const
{
    uint32_t extension_count;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> available(extension_count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, available.data());

    std::set<std::string> required(kDeviceExtensions.begin(), kDeviceExtensions.end());
    for (const auto& ext : available)
    {
        required.erase(ext.extensionName);
    }
    return required.empty();
}

SwapchainSupportDetails VulkanContext::query_swapchain_support(VkPhysicalDevice device) const
{
    SwapchainSupportDetails details;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface_, &details.capabilities);

    uint32_t format_count;
    vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface_, &format_count, nullptr);
    details.formats.resize(format_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface_, &format_count, details.formats.data());

    uint32_t present_count;
    vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface_, &present_count, nullptr);
    details.present_modes.resize(present_count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface_, &present_count, details.present_modes.data());

    return details;
}

bool VulkanContext::pick_physical_device()
{
    uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(instance_, &device_count, nullptr);
    if (device_count == 0)
    {
        std::cerr << "No Vulkan-capable GPUs found.\n";
        return false;
    }

    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(instance_, &device_count, devices.data());

    for (const auto& device : devices)
    {
        QueueFamilyIndices indices = find_queue_families(device);
        bool extensions_supported = check_device_extension_support(device);
        bool swapchain_adequate = false;
        if (extensions_supported)
        {
            auto support = query_swapchain_support(device);
            swapchain_adequate = !support.formats.empty() && !support.present_modes.empty();
        }

        if (indices.is_complete() && extensions_supported && swapchain_adequate)
        {
            physical_device_ = device;
            graphics_queue_family_index_ = indices.graphics_family.value();
            return true;
        }
    }

    std::cerr << "Failed to find a suitable GPU.\n";
    return false;
}

bool VulkanContext::create_logical_device()
{
    QueueFamilyIndices indices = find_queue_families(physical_device_);
    std::set<uint32_t> unique_indices = {indices.graphics_family.value(), indices.present_family.value()};

    float queue_priority = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> queue_create_infos;
    for (uint32_t family : unique_indices)
    {
        VkDeviceQueueCreateInfo q{};
        q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &queue_priority;
        queue_create_infos.push_back(q);
    }

    VkPhysicalDeviceFeatures device_features{};

    VkDeviceCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    create_info.queueCreateInfoCount = static_cast<uint32_t>(queue_create_infos.size());
    create_info.pQueueCreateInfos = queue_create_infos.data();
    create_info.pEnabledFeatures = &device_features;
    create_info.enabledExtensionCount = static_cast<uint32_t>(kDeviceExtensions.size());
    create_info.ppEnabledExtensionNames = kDeviceExtensions.data();

    if (vkCreateDevice(physical_device_, &create_info, nullptr, &device_) != VK_SUCCESS)
    {
        std::cerr << "vkCreateDevice failed.\n";
        return false;
    }

    vkGetDeviceQueue(device_, indices.graphics_family.value(), 0, &graphics_queue_);
    vkGetDeviceQueue(device_, indices.present_family.value(), 0, &present_queue_);
    return true;
}

VkSurfaceFormatKHR VulkanContext::choose_swap_surface_format(const std::vector<VkSurfaceFormatKHR>& available) const
{
    for (const auto& fmt : available)
    {
        if (fmt.format == VK_FORMAT_B8G8R8A8_SRGB && fmt.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            return fmt;
        }
    }
    return available[0];
}

VkPresentModeKHR VulkanContext::choose_present_mode(const std::vector<VkPresentModeKHR>& available) const
{
    for (const auto& mode : available)
    {
        if (mode == VK_PRESENT_MODE_MAILBOX_KHR)
        {
            return mode;
        }
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D VulkanContext::choose_swap_extent(const VkSurfaceCapabilitiesKHR& capabilities) const
{
    if (capabilities.currentExtent.width != UINT32_MAX)
    {
        return capabilities.currentExtent;
    }

    int width = 0;
    int height = 0;
    SDL_GetWindowSize(window_, &width, &height);

    VkExtent2D actual_extent{};
    actual_extent.width = std::clamp(static_cast<uint32_t>(width), capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
    actual_extent.height = std::clamp(static_cast<uint32_t>(height), capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    return actual_extent;
}

bool VulkanContext::create_swapchain()
{
    auto support = query_swapchain_support(physical_device_);
    VkSurfaceFormatKHR surface_format = choose_swap_surface_format(support.formats);
    VkPresentModeKHR present_mode = choose_present_mode(support.present_modes);
    VkExtent2D extent = choose_swap_extent(support.capabilities);

    uint32_t image_count = support.capabilities.minImageCount + 1;
    if (support.capabilities.maxImageCount > 0 && image_count > support.capabilities.maxImageCount)
    {
        image_count = support.capabilities.maxImageCount;
    }

    VkSwapchainCreateInfoKHR create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    create_info.surface = surface_;
    create_info.minImageCount = image_count;
    create_info.imageFormat = surface_format.format;
    create_info.imageColorSpace = surface_format.colorSpace;
    create_info.imageExtent = extent;
    create_info.imageArrayLayers = 1;
    create_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    QueueFamilyIndices indices = find_queue_families(physical_device_);
    uint32_t queue_family_indices[] = {indices.graphics_family.value(), indices.present_family.value()};

    if (indices.graphics_family != indices.present_family)
    {
        create_info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        create_info.queueFamilyIndexCount = 2;
        create_info.pQueueFamilyIndices = queue_family_indices;
    }
    else
    {
        create_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    create_info.preTransform = support.capabilities.currentTransform;
    create_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    create_info.presentMode = present_mode;
    create_info.clipped = VK_TRUE;
    create_info.oldSwapchain = VK_NULL_HANDLE;

    if (vkCreateSwapchainKHR(device_, &create_info, nullptr, &swapchain_) != VK_SUCCESS)
    {
        std::cerr << "vkCreateSwapchainKHR failed.\n";
        return false;
    }

    vkGetSwapchainImagesKHR(device_, swapchain_, &image_count, nullptr);
    swapchain_images_.resize(image_count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &image_count, swapchain_images_.data());

    swapchain_image_format_ = surface_format.format;
    swapchain_extent_ = extent;
    return true;
}

bool VulkanContext::create_image_views()
{
    swapchain_image_views_.resize(swapchain_images_.size());

    for (size_t i = 0; i < swapchain_images_.size(); ++i)
    {
        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = swapchain_images_[i];
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = swapchain_image_format_;
        view_info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        view_info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        view_info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        view_info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
        view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view_info.subresourceRange.baseMipLevel = 0;
        view_info.subresourceRange.levelCount = 1;
        view_info.subresourceRange.baseArrayLayer = 0;
        view_info.subresourceRange.layerCount = 1;

        if (vkCreateImageView(device_, &view_info, nullptr, &swapchain_image_views_[i]) != VK_SUCCESS)
        {
            std::cerr << "vkCreateImageView failed\n";
            return false;
        }
    }
    return true;
}

bool VulkanContext::create_render_pass()
{
    VkAttachmentDescription color_attachment{};
    color_attachment.format = swapchain_image_format_;
    color_attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color_attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color_attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color_attachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference color_attachment_ref{};
    color_attachment_ref.attachment = 0;
    color_attachment_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_attachment_ref;

    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.srcAccessMask = 0;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo render_pass_info{};
    render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    render_pass_info.attachmentCount = 1;
    render_pass_info.pAttachments = &color_attachment;
    render_pass_info.subpassCount = 1;
    render_pass_info.pSubpasses = &subpass;
    render_pass_info.dependencyCount = 1;
    render_pass_info.pDependencies = &dependency;

    if (vkCreateRenderPass(device_, &render_pass_info, nullptr, &render_pass_) != VK_SUCCESS)
    {
        std::cerr << "vkCreateRenderPass failed.\n";
        return false;
    }
    return true;
}

bool VulkanContext::create_descriptor_set_layout()
{
    VkDescriptorSetLayoutBinding pos_binding{};
    pos_binding.binding = 0;
    pos_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pos_binding.descriptorCount = 1;
    pos_binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutBinding vel_binding{};
    vel_binding.binding = 1;
    vel_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    vel_binding.descriptorCount = 1;
    vel_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    VkDescriptorSetLayoutBinding bindings[] = {pos_binding, vel_binding};
    info.bindingCount = 2;
    info.pBindings = bindings;

    if (vkCreateDescriptorSetLayout(device_, &info, nullptr, &descriptor_set_layout_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create descriptor set layout.\n";
        return false;
    }

    // Count sort layout
    VkDescriptorSetLayoutBinding cs_bindings[6]{};
    cs_bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // InputItems
    cs_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // InputKeys
    cs_bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // SortedItems
    cs_bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // SortedKeys
    cs_bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // Counts
    cs_bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // Offsets
    VkDescriptorSetLayoutCreateInfo cs_info{};
    cs_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    cs_info.bindingCount = 6;
    cs_info.pBindings = cs_bindings;
    if (vkCreateDescriptorSetLayout(device_, &cs_info, nullptr, &count_sort_set_layout_) != VK_SUCCESS) return false;

    // Scan layout
    VkDescriptorSetLayoutBinding scan_bindings[2]{};
    scan_bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // Elements
    scan_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // GroupSums
    VkDescriptorSetLayoutCreateInfo scan_info{};
    scan_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    scan_info.bindingCount = 2;
    scan_info.pBindings = scan_bindings;
    if (vkCreateDescriptorSetLayout(device_, &scan_info, nullptr, &scan_set_layout_) != VK_SUCCESS) return false;

    // Hash layout
    VkDescriptorSetLayoutBinding hash_bindings[2]{};
    hash_bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // positions
    hash_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // keys
    VkDescriptorSetLayoutCreateInfo hash_info{};
    hash_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    hash_info.bindingCount = 2;
    hash_info.pBindings = hash_bindings;
    if (vkCreateDescriptorSetLayout(device_, &hash_info, nullptr, &hash_set_layout_) != VK_SUCCESS) return false;

    // Reorder layout
    VkDescriptorSetLayoutBinding reorder_bindings[3]{};
    reorder_bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // pos in
    reorder_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // sorted indices
    reorder_bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // pos out
    VkDescriptorSetLayoutCreateInfo reorder_info{};
    reorder_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    reorder_info.bindingCount = 3;
    reorder_info.pBindings = reorder_bindings;
    if (vkCreateDescriptorSetLayout(device_, &reorder_info, nullptr, &reorder_set_layout_) != VK_SUCCESS) return false;

    VkDescriptorSetLayoutBinding reorder_vel_bindings[3]{};
    reorder_vel_bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // vel in
    reorder_vel_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // sorted indices
    reorder_vel_bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // vel out
    VkDescriptorSetLayoutCreateInfo reorder_vel_info{};
    reorder_vel_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    reorder_vel_info.bindingCount = 3;
    reorder_vel_info.pBindings = reorder_vel_bindings;
    if (vkCreateDescriptorSetLayout(device_, &reorder_vel_info, nullptr, &reorder_vel_set_layout_) != VK_SUCCESS) return false;

    // Density layout
    VkDescriptorSetLayoutBinding density_bindings[4]{};
    density_bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // positions (reordered)
    density_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // keys
    density_bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // offsets
    density_bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // densities out
    VkDescriptorSetLayoutCreateInfo density_info{};
    density_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    density_info.bindingCount = 4;
    density_info.pBindings = density_bindings;
    if (vkCreateDescriptorSetLayout(device_, &density_info, nullptr, &density_set_layout_) != VK_SUCCESS) return false;

    // Pressure layout
    VkDescriptorSetLayoutBinding pressure_bindings[5]{};
    pressure_bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // positions
    pressure_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // velocities
    pressure_bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // densities
    pressure_bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // keys
    pressure_bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}; // offsets
    VkDescriptorSetLayoutCreateInfo pressure_info{};
    pressure_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    pressure_info.bindingCount = 5;
    pressure_info.pBindings = pressure_bindings;
    if (vkCreateDescriptorSetLayout(device_, &pressure_info, nullptr, &pressure_set_layout_) != VK_SUCCESS) return false;

    return true;
}

uint32_t VulkanContext::find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags properties) const
{
    VkPhysicalDeviceMemoryProperties mem_properties;
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_properties);

    for (uint32_t i = 0; i < mem_properties.memoryTypeCount; ++i)
    {
        if ((type_filter & (1u << i)) && (mem_properties.memoryTypes[i].propertyFlags & properties) == properties)
        {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VulkanContext::create_particle_buffer(uint32_t count)
{
    particle_count_ = count;
    // Choose a hash bucket count; use a simple power-of-two >= particle_count_ * 2 to reduce collisions.
    auto next_pow2 = [](uint32_t v) {
        v = v == 0 ? 1 : v;
        v--;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return v + 1;
    };
    bucket_count_ = std::max<uint32_t>(next_pow2(particle_count_ * 2), 512u);
    spawn_config_.particles_per_axis = std::max(1, static_cast<int>(std::ceil(std::cbrt(static_cast<float>(count)))));
    spawn_config_.total_count = static_cast<int>(count);
    VkDeviceSize buffer_size = sizeof(float) * 4 * particle_count_; // vec4 per particle

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = buffer_size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &buffer_info, nullptr, &particle_buffer_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create particle buffer.\n";
        return false;
    }

    VkMemoryRequirements mem_requirements;
    vkGetBufferMemoryRequirements(device_, particle_buffer_, &mem_requirements);

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = mem_requirements.size;
    alloc_info.memoryTypeIndex = find_memory_type(mem_requirements.memoryTypeBits,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (alloc_info.memoryTypeIndex == UINT32_MAX)
    {
        std::cerr << "No suitable memory type for particle buffer.\n";
        return false;
    }

    if (vkAllocateMemory(device_, &alloc_info, nullptr, &particle_buffer_memory_) != VK_SUCCESS)
    {
        std::cerr << "Failed to allocate particle buffer memory.\n";
        return false;
    }

    vkBindBufferMemory(device_, particle_buffer_, particle_buffer_memory_, 0);

    // Populate with a jittered cube distribution centered at origin.
    std::vector<float> data;
    std::vector<float> vel;
    generate_spawn(spawn_config_, data, vel);
    particle_base_ = data;

    void* mapped = nullptr;
    vkMapMemory(device_, particle_buffer_memory_, 0, buffer_size, 0, &mapped);
    std::memcpy(mapped, data.data(), data.size() * sizeof(float));
    vkUnmapMemory(device_, particle_buffer_memory_);
    return true;
}

bool VulkanContext::create_quad_vertex_buffer()
{
    const float quad[] = {
        -1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f, -1.0f,
         1.0f,  1.0f
    };
    VkDeviceSize buffer_size = sizeof(quad);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = buffer_size;
    buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &buffer_info, nullptr, &quad_vertex_buffer_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create quad vertex buffer.\n";
        return false;
    }

    VkMemoryRequirements mem_requirements;
    vkGetBufferMemoryRequirements(device_, quad_vertex_buffer_, &mem_requirements);

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = mem_requirements.size;
    alloc_info.memoryTypeIndex = find_memory_type(mem_requirements.memoryTypeBits,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (alloc_info.memoryTypeIndex == UINT32_MAX)
    {
        std::cerr << "No suitable memory type for quad buffer.\n";
        return false;
    }

    if (vkAllocateMemory(device_, &alloc_info, nullptr, &quad_vertex_memory_) != VK_SUCCESS)
    {
        std::cerr << "Failed to allocate quad buffer memory.\n";
        return false;
    }

    vkBindBufferMemory(device_, quad_vertex_buffer_, quad_vertex_memory_, 0);

    void* mapped = nullptr;
    vkMapMemory(device_, quad_vertex_memory_, 0, buffer_size, 0, &mapped);
    std::memcpy(mapped, quad, sizeof(quad));
    vkUnmapMemory(device_, quad_vertex_memory_);
    return true;
}

bool VulkanContext::create_descriptor_pool_and_set()
{
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 128;

    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 10;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;

    if (vkCreateDescriptorPool(device_, &pool_info, nullptr, &descriptor_pool_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create descriptor pool.\n";
        return false;
    }

    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = descriptor_pool_;
    alloc_info.descriptorSetCount = 2;
    VkDescriptorSetLayout layouts[2] = {descriptor_set_layout_, descriptor_set_layout_};
    alloc_info.pSetLayouts = layouts;

    VkDescriptorSet sets[2]{};
    if (vkAllocateDescriptorSets(device_, &alloc_info, sets) != VK_SUCCESS)
    {
        std::cerr << "Failed to allocate descriptor sets.\n";
        return false;
    }
    descriptor_set_ = sets[0];     // graphics (reordered)
    descriptor_set_sim_ = sets[1]; // simulation (canonical)

    VkDescriptorBufferInfo pos_info{};
    pos_info.buffer = reordered_positions_buffer_;
    pos_info.offset = 0;
    pos_info.range = VK_WHOLE_SIZE;

    VkDescriptorBufferInfo vel_info{};
    vel_info.buffer = reordered_velocities_buffer_;
    vel_info.offset = 0;
    vel_info.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[4]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = descriptor_set_;
    writes[0].dstBinding = 0;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].descriptorCount = 1;
    writes[0].pBufferInfo = &pos_info;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = descriptor_set_;
    writes[1].dstBinding = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].descriptorCount = 1;
    writes[1].pBufferInfo = &vel_info;

    // simulation set (canonical)
    VkDescriptorBufferInfo sim_pos{particle_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo sim_vel{velocity_buffer_, 0, VK_WHOLE_SIZE};
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = descriptor_set_sim_;
    writes[2].dstBinding = 0;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].descriptorCount = 1;
    writes[2].pBufferInfo = &sim_pos;

    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = descriptor_set_sim_;
    writes[3].dstBinding = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].descriptorCount = 1;
    writes[3].pBufferInfo = &sim_vel;

    vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);
    return true;
}

bool VulkanContext::create_sort_descriptor_sets()
{
    // Count/sort set
    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = descriptor_pool_;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &count_sort_set_layout_;
    if (vkAllocateDescriptorSets(device_, &alloc_info, &count_sort_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo items_info{index_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo keys_info{hash_keys_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo sorted_items_info{sorted_indices_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo sorted_keys_info{sorted_keys_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo counts_info{counts_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo offsets_info{offsets_buffer_, 0, VK_WHOLE_SIZE};

    VkWriteDescriptorSet writes[6]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, count_sort_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &items_info, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, count_sort_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &keys_info, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, count_sort_set_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sorted_items_info, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, count_sort_set_, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sorted_keys_info, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, count_sort_set_, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &counts_info, nullptr};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, count_sort_set_, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &offsets_info, nullptr};
    vkUpdateDescriptorSets(device_, 6, writes, 0, nullptr);

    // Scan set
    VkDescriptorSetAllocateInfo scan_alloc{};
    scan_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    scan_alloc.descriptorPool = descriptor_pool_;
    scan_alloc.descriptorSetCount = 1;
    scan_alloc.pSetLayouts = &scan_set_layout_;
    if (vkAllocateDescriptorSets(device_, &scan_alloc, &scan_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo scan_elements{offsets_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo scan_group{scan_group_sums_buffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet scan_writes[2]{};
    scan_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scan_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &scan_elements, nullptr};
    scan_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scan_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &scan_group, nullptr};
    vkUpdateDescriptorSets(device_, 2, scan_writes, 0, nullptr);

    // Hash set
    VkDescriptorSetAllocateInfo hash_alloc{};
    hash_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    hash_alloc.descriptorPool = descriptor_pool_;
    hash_alloc.descriptorSetCount = 1;
    hash_alloc.pSetLayouts = &hash_set_layout_;
    if (vkAllocateDescriptorSets(device_, &hash_alloc, &hash_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo pos_info{particle_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo key_info{hash_keys_buffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet hash_writes[2]{};
    hash_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hash_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pos_info, nullptr};
    hash_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hash_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &key_info, nullptr};
    vkUpdateDescriptorSets(device_, 2, hash_writes, 0, nullptr);

    // Reorder positions set
    VkDescriptorSetAllocateInfo reorder_alloc{};
    reorder_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    reorder_alloc.descriptorPool = descriptor_pool_;
    reorder_alloc.descriptorSetCount = 1;
    reorder_alloc.pSetLayouts = &reorder_set_layout_;
    if (vkAllocateDescriptorSets(device_, &reorder_alloc, &reorder_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo pos_in{particle_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo sorted_idx{sorted_indices_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo pos_out{reordered_positions_buffer_, 0, VK_WHOLE_SIZE};

    VkWriteDescriptorSet reorder_writes[3]{};
    reorder_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, reorder_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pos_in, nullptr};
    reorder_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, reorder_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sorted_idx, nullptr};
    reorder_writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, reorder_set_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pos_out, nullptr};
    vkUpdateDescriptorSets(device_, 3, reorder_writes, 0, nullptr);

    // Reorder velocities set
    VkDescriptorSetAllocateInfo reorder_vel_alloc{};
    reorder_vel_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    reorder_vel_alloc.descriptorPool = descriptor_pool_;
    reorder_vel_alloc.descriptorSetCount = 1;
    reorder_vel_alloc.pSetLayouts = &reorder_vel_set_layout_;
    if (vkAllocateDescriptorSets(device_, &reorder_vel_alloc, &reorder_vel_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo vel_in{velocity_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo vel_out{reordered_velocities_buffer_, 0, VK_WHOLE_SIZE};

    VkWriteDescriptorSet reorder_vel_writes[3]{};
    reorder_vel_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, reorder_vel_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vel_in, nullptr};
    reorder_vel_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, reorder_vel_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sorted_idx, nullptr};
    reorder_vel_writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, reorder_vel_set_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vel_out, nullptr};
    vkUpdateDescriptorSets(device_, 3, reorder_vel_writes, 0, nullptr);

    // Copyback velocities set (sorted -> canonical)
    VkDescriptorSetAllocateInfo copyback_vel_alloc{};
    copyback_vel_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    copyback_vel_alloc.descriptorPool = descriptor_pool_;
    copyback_vel_alloc.descriptorSetCount = 1;
    copyback_vel_alloc.pSetLayouts = &reorder_vel_set_layout_;
    if (vkAllocateDescriptorSets(device_, &copyback_vel_alloc, &copyback_vel_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo vel_sorted_in{reordered_velocities_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo vel_canonical_out{velocity_buffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet copyback_vel_writes[3]{};
    copyback_vel_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, copyback_vel_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vel_sorted_in, nullptr};
    copyback_vel_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, copyback_vel_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sorted_idx, nullptr};
    copyback_vel_writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, copyback_vel_set_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vel_canonical_out, nullptr};
    vkUpdateDescriptorSets(device_, 3, copyback_vel_writes, 0, nullptr);

    // Density set
    VkDescriptorSetAllocateInfo density_alloc{};
    density_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    density_alloc.descriptorPool = descriptor_pool_;
    density_alloc.descriptorSetCount = 1;
    density_alloc.pSetLayouts = &density_set_layout_;
    if (vkAllocateDescriptorSets(device_, &density_alloc, &density_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo dens_pos{reordered_positions_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo dens_keys{sorted_keys_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo dens_offsets{offsets_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo dens_out{density_buffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet dens_writes[4]{};
    dens_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, density_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dens_pos, nullptr};
    dens_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, density_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dens_keys, nullptr};
    dens_writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, density_set_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dens_offsets, nullptr};
    dens_writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, density_set_, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dens_out, nullptr};
    vkUpdateDescriptorSets(device_, 4, dens_writes, 0, nullptr);

    // Pressure set
    VkDescriptorSetAllocateInfo pressure_alloc{};
    pressure_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    pressure_alloc.descriptorPool = descriptor_pool_;
    pressure_alloc.descriptorSetCount = 1;
    pressure_alloc.pSetLayouts = &pressure_set_layout_;
    if (vkAllocateDescriptorSets(device_, &pressure_alloc, &pressure_set_) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo pres_pos{reordered_positions_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo pres_vel{reordered_velocities_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo pres_dens{density_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo pres_keys{sorted_keys_buffer_, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo pres_offsets{offsets_buffer_, 0, VK_WHOLE_SIZE};

    VkWriteDescriptorSet pres_writes[5]{};
    pres_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pressure_set_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pres_pos, nullptr};
    pres_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pressure_set_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pres_vel, nullptr};
    pres_writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pressure_set_, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pres_dens, nullptr};
    pres_writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pressure_set_, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pres_keys, nullptr};
    pres_writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pressure_set_, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pres_offsets, nullptr};
    vkUpdateDescriptorSets(device_, 5, pres_writes, 0, nullptr);

    return true;
}

bool VulkanContext::create_particle_resources()
{
    if (!create_particle_buffer(particle_count_)) return false;
    if (!create_velocity_buffer(particle_count_)) return false;
    if (!create_hash_buffer(particle_count_)) return false;
    if (!create_sort_buffers(particle_count_)) return false;
    if (!create_reorder_buffers(particle_count_)) return false;
    // Seed reordered buffers with initial data so first frame has valid values
    if (!particle_base_.empty())
    {
        VkDeviceSize buf_size = sizeof(float) * particle_base_.size();
        void* mapped = nullptr;
        if (vkMapMemory(device_, reordered_positions_memory_, 0, buf_size, 0, &mapped) == VK_SUCCESS)
        {
            std::memcpy(mapped, particle_base_.data(), buf_size);
            vkUnmapMemory(device_, reordered_positions_memory_);
        }
    }
    {
        std::vector<float> zeros(particle_count_ * 4, 0.0f);
        void* mapped = nullptr;
        if (vkMapMemory(device_, reordered_velocities_memory_, 0, zeros.size() * sizeof(float), 0, &mapped) == VK_SUCCESS)
        {
            std::memcpy(mapped, zeros.data(), zeros.size() * sizeof(float));
            vkUnmapMemory(device_, reordered_velocities_memory_);
        }
    }
    // Density buffer
    VkDeviceSize density_size = sizeof(float) * 2 * particle_count_;
    VkBufferCreateInfo density_info{};
    density_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    density_info.size = density_size;
    density_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    density_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &density_info, nullptr, &density_buffer_) != VK_SUCCESS) return false;
    VkMemoryRequirements density_req{};
    vkGetBufferMemoryRequirements(device_, density_buffer_, &density_req);
    VkMemoryAllocateInfo density_alloc{};
    density_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    density_alloc.allocationSize = density_req.size;
    density_alloc.memoryTypeIndex = find_memory_type(density_req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (density_alloc.memoryTypeIndex == UINT32_MAX) return false;
    if (vkAllocateMemory(device_, &density_alloc, nullptr, &density_memory_) != VK_SUCCESS) return false;
    vkBindBufferMemory(device_, density_buffer_, density_memory_, 0);
    if (!create_quad_vertex_buffer()) return false;
    if (!create_descriptor_pool_and_set()) return false;
    if (!create_sort_descriptor_sets()) return false;
    return true;
}

void VulkanContext::destroy_particle_resources()
{
    if (quad_vertex_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, quad_vertex_buffer_, nullptr);
        quad_vertex_buffer_ = VK_NULL_HANDLE;
    }
    if (quad_vertex_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, quad_vertex_memory_, nullptr);
        quad_vertex_memory_ = VK_NULL_HANDLE;
    }

    if (particle_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, particle_buffer_, nullptr);
        particle_buffer_ = VK_NULL_HANDLE;
    }
    if (particle_buffer_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, particle_buffer_memory_, nullptr);
        particle_buffer_memory_ = VK_NULL_HANDLE;
    }
    if (velocity_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, velocity_buffer_, nullptr);
        velocity_buffer_ = VK_NULL_HANDLE;
    }
    if (velocity_buffer_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, velocity_buffer_memory_, nullptr);
        velocity_buffer_memory_ = VK_NULL_HANDLE;
    }
    if (hash_keys_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, hash_keys_buffer_, nullptr);
        hash_keys_buffer_ = VK_NULL_HANDLE;
    }
    if (hash_keys_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, hash_keys_memory_, nullptr);
        hash_keys_memory_ = VK_NULL_HANDLE;
    }
    if (counts_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, counts_buffer_, nullptr);
        counts_buffer_ = VK_NULL_HANDLE;
    }
    if (counts_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, counts_memory_, nullptr);
        counts_memory_ = VK_NULL_HANDLE;
    }
    if (offsets_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, offsets_buffer_, nullptr);
        offsets_buffer_ = VK_NULL_HANDLE;
    }
    if (offsets_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, offsets_memory_, nullptr);
        offsets_memory_ = VK_NULL_HANDLE;
    }
    if (sorted_keys_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, sorted_keys_buffer_, nullptr);
        sorted_keys_buffer_ = VK_NULL_HANDLE;
    }
    if (sorted_keys_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, sorted_keys_memory_, nullptr);
        sorted_keys_memory_ = VK_NULL_HANDLE;
    }
    if (sorted_indices_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, sorted_indices_buffer_, nullptr);
        sorted_indices_buffer_ = VK_NULL_HANDLE;
    }
    if (sorted_indices_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, sorted_indices_memory_, nullptr);
        sorted_indices_memory_ = VK_NULL_HANDLE;
    }
    if (scan_group_sums_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, scan_group_sums_buffer_, nullptr);
        scan_group_sums_buffer_ = VK_NULL_HANDLE;
    }
    if (scan_group_sums_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, scan_group_sums_memory_, nullptr);
        scan_group_sums_memory_ = VK_NULL_HANDLE;
    }
    if (density_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, density_buffer_, nullptr);
        density_buffer_ = VK_NULL_HANDLE;
    }
    if (density_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, density_memory_, nullptr);
        density_memory_ = VK_NULL_HANDLE;
    }
    if (reordered_positions_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, reordered_positions_buffer_, nullptr);
        reordered_positions_buffer_ = VK_NULL_HANDLE;
    }
    if (reordered_positions_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, reordered_positions_memory_, nullptr);
        reordered_positions_memory_ = VK_NULL_HANDLE;
    }
    if (reordered_velocities_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, reordered_velocities_buffer_, nullptr);
        reordered_velocities_buffer_ = VK_NULL_HANDLE;
    }
    if (reordered_velocities_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, reordered_velocities_memory_, nullptr);
        reordered_velocities_memory_ = VK_NULL_HANDLE;
    }
    if (index_buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, index_buffer_, nullptr);
        index_buffer_ = VK_NULL_HANDLE;
    }
    if (index_memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, index_memory_, nullptr);
        index_memory_ = VK_NULL_HANDLE;
    }
    if (descriptor_pool_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
        descriptor_pool_ = VK_NULL_HANDLE;
        descriptor_set_ = VK_NULL_HANDLE;
        descriptor_set_sim_ = VK_NULL_HANDLE;
        count_sort_set_ = VK_NULL_HANDLE;
        scan_set_ = VK_NULL_HANDLE;
        hash_set_ = VK_NULL_HANDLE;
        reorder_set_ = VK_NULL_HANDLE;
        reorder_vel_set_ = VK_NULL_HANDLE;
        copyback_vel_set_ = VK_NULL_HANDLE;
        density_set_ = VK_NULL_HANDLE;
        pressure_set_ = VK_NULL_HANDLE;
    }
    particle_base_.clear();
}

bool VulkanContext::create_velocity_buffer(uint32_t count)
{
    VkDeviceSize buffer_size = sizeof(float) * 4 * count;

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = buffer_size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &buffer_info, nullptr, &velocity_buffer_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create velocity buffer.\n";
        return false;
    }

    VkMemoryRequirements mem_requirements;
    vkGetBufferMemoryRequirements(device_, velocity_buffer_, &mem_requirements);

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = mem_requirements.size;
    alloc_info.memoryTypeIndex = find_memory_type(mem_requirements.memoryTypeBits,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (alloc_info.memoryTypeIndex == UINT32_MAX)
    {
        std::cerr << "No suitable memory type for velocity buffer.\n";
        return false;
    }

    if (vkAllocateMemory(device_, &alloc_info, nullptr, &velocity_buffer_memory_) != VK_SUCCESS)
    {
        std::cerr << "Failed to allocate velocity buffer memory.\n";
        return false;
    }

    vkBindBufferMemory(device_, velocity_buffer_, velocity_buffer_memory_, 0);

    // Initialize to zero velocities
    std::vector<float> zeros(count * 4, 0.0f);
    void* mapped = nullptr;
    vkMapMemory(device_, velocity_buffer_memory_, 0, buffer_size, 0, &mapped);
    std::memcpy(mapped, zeros.data(), zeros.size() * sizeof(float));
    vkUnmapMemory(device_, velocity_buffer_memory_);
    return true;
}

bool VulkanContext::create_hash_buffer(uint32_t count)
{
    VkDeviceSize buffer_size = sizeof(uint32_t) * count;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = buffer_size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &info, nullptr, &hash_keys_buffer_) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, hash_keys_buffer_, &req);
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (alloc.memoryTypeIndex == UINT32_MAX) return false;
    if (vkAllocateMemory(device_, &alloc, nullptr, &hash_keys_memory_) != VK_SUCCESS) return false;
    vkBindBufferMemory(device_, hash_keys_buffer_, hash_keys_memory_, 0);
    // init zeros
    std::vector<uint32_t> zeros(count, 0);
    void* mapped = nullptr;
    vkMapMemory(device_, hash_keys_memory_, 0, buffer_size, 0, &mapped);
    std::memcpy(mapped, zeros.data(), zeros.size() * sizeof(uint32_t));
    vkUnmapMemory(device_, hash_keys_memory_);
    return true;
}

bool VulkanContext::create_sort_buffers(uint32_t count)
{
    auto make_buf = [&](VkBuffer& buf, VkDeviceMemory& mem, VkDeviceSize size) -> bool {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &info, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (alloc.memoryTypeIndex == UINT32_MAX) return false;
        if (vkAllocateMemory(device_, &alloc, nullptr, &mem) != VK_SUCCESS) return false;
        vkBindBufferMemory(device_, buf, mem, 0);
        return true;
    };

    VkDeviceSize bucketSize = sizeof(uint32_t) * bucket_count_;
    VkDeviceSize particleSize = sizeof(uint32_t) * count;
    if (!make_buf(counts_buffer_, counts_memory_, bucketSize)) return false;
    if (!make_buf(offsets_buffer_, offsets_memory_, bucketSize)) return false;
    if (!make_buf(sorted_keys_buffer_, sorted_keys_memory_, particleSize)) return false;
    if (!make_buf(sorted_indices_buffer_, sorted_indices_memory_, particleSize)) return false;
    if (!make_buf(index_buffer_, index_memory_, particleSize)) return false;

    // group sums sized to ceil(bucket_count_ / (2*256))
    uint32_t groups = (bucket_count_ + 512 - 1) / 512;
    VkDeviceSize groupSize = sizeof(uint32_t) * groups;
    if (!make_buf(scan_group_sums_buffer_, scan_group_sums_memory_, groupSize)) return false;

    // init index buffer with 0..n-1
    std::vector<uint32_t> indices(count);
    for (uint32_t i = 0; i < count; ++i) indices[i] = i;
    void* mapped = nullptr;
    vkMapMemory(device_, index_memory_, 0, particleSize, 0, &mapped);
    std::memcpy(mapped, indices.data(), particleSize);
    vkUnmapMemory(device_, index_memory_);

    return true;
}

bool VulkanContext::create_reorder_buffers(uint32_t count)
{
    VkDeviceSize bufSize = sizeof(float) * 4 * count;
    auto make_buf = [&](VkBuffer& buf, VkDeviceMemory& mem) -> bool {
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = bufSize;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &info, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (alloc.memoryTypeIndex == UINT32_MAX) return false;
        if (vkAllocateMemory(device_, &alloc, nullptr, &mem) != VK_SUCCESS) return false;
        vkBindBufferMemory(device_, buf, mem, 0);
        return true;
    };

    return make_buf(reordered_positions_buffer_, reordered_positions_memory_) &&
           make_buf(reordered_velocities_buffer_, reordered_velocities_memory_);
}

void VulkanContext::animate_particles(float time_seconds)
{
    if (particle_buffer_memory_ == VK_NULL_HANDLE || particle_base_.empty()) return;

    VkDeviceSize buffer_size = sizeof(float) * 4 * particle_count_;
    void* mapped = nullptr;
    if (vkMapMemory(device_, particle_buffer_memory_, 0, buffer_size, 0, &mapped) != VK_SUCCESS)
    {
        return;
    }
    float* out = static_cast<float*>(mapped);

    // Simple swirling animation around Y-axis with gentle vertical bobbing
    float angular_speed = 0.8f;
    for (uint32_t i = 0; i < particle_count_; ++i)
    {
        float bx = particle_base_[i * 4 + 0];
        float by = particle_base_[i * 4 + 1];
        float bz = particle_base_[i * 4 + 2];

        float radius = std::sqrt(bx * bx + bz * bz);
        float angle = std::atan2(bz, bx) + time_seconds * angular_speed;
        float y = by + 0.1f * std::sin(time_seconds + radius * 10.0f);

        out[i * 4 + 0] = radius * std::cos(angle);
        out[i * 4 + 1] = y;
        out[i * 4 + 2] = radius * std::sin(angle);
        out[i * 4 + 3] = 1.0f;
    }

    vkUnmapMemory(device_, particle_buffer_memory_);
}

void VulkanContext::set_camera(const float* view_proj_4x4, const std::array<float, 3>& cam_right, const std::array<float, 3>& cam_up, float point_scale)
{
    std::memcpy(camera_params_.view_proj, view_proj_4x4, sizeof(camera_params_.view_proj));
    camera_params_.cam_right = cam_right;
    camera_params_.cam_up = cam_up;
    camera_params_.point_scale = point_scale;
}

bool VulkanContext::init_imgui(SDL_Window* window)
{
#if FLUID_HAS_IMGUI
    // Descriptor pool for ImGui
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
    if (vkCreateDescriptorPool(device_, &pool_info, nullptr, &imgui_pool_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create ImGui descriptor pool.\n";
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();

    ImGui_ImplSDL3_InitForVulkan(window);
    ImGui_ImplVulkan_InitInfo info{};
    info.Instance = instance_;
    info.PhysicalDevice = physical_device_;
    info.Device = device_;
    info.QueueFamily = graphics_queue_family_index_;
    info.Queue = graphics_queue_;
    info.PipelineCache = VK_NULL_HANDLE;
    info.DescriptorPool = imgui_pool_;
    info.Subpass = 0;
    info.MinImageCount = swapchain_image_count();
    info.ImageCount = swapchain_image_count();
    info.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.RenderPass = render_pass_;

    if (!ImGui_ImplVulkan_Init(&info))
    {
        std::cerr << "ImGui_ImplVulkan_Init failed.\n";
        return false;
    }

    ImGui_ImplVulkan_CreateFontsTexture();

    imgui_initialized_ = true;
    return true;
#else
    (void)window;
    return false;
#endif
}

void VulkanContext::destroy_imgui()
{
#if FLUID_HAS_IMGUI
    // ImGui shutdown is handled by ImGuiLayer; keep this as a safety noop.
    imgui_initialized_ = false;
#endif
}

void VulkanContext::reset_simulation()
{
    // Reset positions to initial spawn and zero velocities (both original and reordered buffers)
    auto copy_to_buffer = [&](VkDeviceMemory mem, const void* src, size_t bytes) {
        if (!mem) return;
        void* mapped = nullptr;
        if (vkMapMemory(device_, mem, 0, bytes, 0, &mapped) == VK_SUCCESS)
        {
            std::memcpy(mapped, src, bytes);
            vkUnmapMemory(device_, mem);
        }
    };

    if (particle_base_.size() == particle_count_ * 4)
    {
        VkDeviceSize buf_size = sizeof(float) * particle_base_.size();
        copy_to_buffer(particle_buffer_memory_, particle_base_.data(), buf_size);
        copy_to_buffer(reordered_positions_memory_, particle_base_.data(), buf_size);
    }

    std::vector<float> zeros(particle_count_ * 4, 0.0f);
    copy_to_buffer(velocity_buffer_memory_, zeros.data(), zeros.size() * sizeof(float));
    copy_to_buffer(reordered_velocities_memory_, zeros.data(), zeros.size() * sizeof(float));

    auto clear_buffer = [&](VkDeviceMemory mem, size_t bytes) {
        if (!mem) return;
        void* mapped = nullptr;
        if (vkMapMemory(device_, mem, 0, bytes, 0, &mapped) == VK_SUCCESS)
        {
            std::memset(mapped, 0, bytes);
            vkUnmapMemory(device_, mem);
        }
    };

    clear_buffer(counts_memory_, sizeof(uint32_t) * particle_count_);
    clear_buffer(offsets_memory_, sizeof(uint32_t) * particle_count_);
    clear_buffer(sorted_keys_memory_, sizeof(uint32_t) * particle_count_);
    clear_buffer(sorted_indices_memory_, sizeof(uint32_t) * particle_count_);
    clear_buffer(hash_keys_memory_, sizeof(uint32_t) * particle_count_);
    clear_buffer(density_memory_, sizeof(float) * 2 * particle_count_);
    clear_buffer(reordered_positions_memory_, sizeof(float) * 4 * particle_count_);
    clear_buffer(reordered_velocities_memory_, sizeof(float) * 4 * particle_count_);

    // Reset index buffer to 0..n-1
    if (index_memory_)
    {
        std::vector<uint32_t> idx(particle_count_);
        for (uint32_t i = 0; i < particle_count_; ++i) idx[i] = i;
        void* mapped = nullptr;
        if (vkMapMemory(device_, index_memory_, 0, idx.size() * sizeof(uint32_t), 0, &mapped) == VK_SUCCESS)
        {
            std::memcpy(mapped, idx.data(), idx.size() * sizeof(uint32_t));
            vkUnmapMemory(device_, index_memory_);
        }
    }
}

bool VulkanContext::respawn_particles(bool force_recreate)
{
    uint32_t axis = static_cast<uint32_t>(std::max(1, spawn_config_.particles_per_axis));
    spawn_config_.particles_per_axis = static_cast<int>(axis);
    uint32_t desired_count = spawn_config_.total_count > 0 ? static_cast<uint32_t>(spawn_config_.total_count) : axis * axis * axis;
    bool count_changed = desired_count != particle_count_;
    particle_count_ = desired_count;

    std::vector<float> positions;
    std::vector<float> velocities;
    generate_spawn(spawn_config_, positions, velocities);
    particle_base_ = positions;

    if (count_changed || force_recreate || particle_buffer_ == VK_NULL_HANDLE)
    {
        wait_idle();
        destroy_particle_resources();
        if (!create_particle_resources())
        {
            std::cerr << "Failed to recreate particle resources for respawn.\n";
            return false;
        }
    }

    reset_simulation();
    return true;
}

bool VulkanContext::create_graphics_pipeline()
{
    destroy_pipeline();
    if (count_sort_pipeline_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device_, count_sort_pipeline_layout_, nullptr);
        count_sort_pipeline_layout_ = VK_NULL_HANDLE;
    }
    if (count_sort_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, count_sort_pipeline_, nullptr);
        count_sort_pipeline_ = VK_NULL_HANDLE;
    }
    if (scan_pipeline_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device_, scan_pipeline_layout_, nullptr);
        scan_pipeline_layout_ = VK_NULL_HANDLE;
    }
    if (scan_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, scan_pipeline_, nullptr);
        scan_pipeline_ = VK_NULL_HANDLE;
    }
    if (hash_pipeline_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device_, hash_pipeline_layout_, nullptr);
        hash_pipeline_layout_ = VK_NULL_HANDLE;
    }
    if (hash_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, hash_pipeline_, nullptr);
        hash_pipeline_ = VK_NULL_HANDLE;
    }

#ifndef FLUID_SHADER_DIR
#define FLUID_SHADER_DIR ""
#endif
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto vert_code = read_file((shader_dir / "particles.vert.spv").string());
    auto frag_code = read_file((shader_dir / "particles.frag.spv").string());

    if (vert_code.empty() || frag_code.empty())
    {
        std::cerr << "Failed to load shader SPIR-V from " << shader_dir << "\n";
        return false;
    }

    auto create_module = [&](const std::vector<char>& code, VkShaderModule& out) -> bool {
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = code.size();
        info.pCode = reinterpret_cast<const uint32_t*>(code.data());
        return vkCreateShaderModule(device_, &info, nullptr, &out) == VK_SUCCESS;
    };

    VkShaderModule vert_module = VK_NULL_HANDLE;
    VkShaderModule frag_module = VK_NULL_HANDLE;

    if (!create_module(vert_code, vert_module) || !create_module(frag_code, frag_module))
    {
        std::cerr << "Failed to create shader modules.\n";
        if (vert_module) vkDestroyShaderModule(device_, vert_module, nullptr);
        if (frag_module) vkDestroyShaderModule(device_, frag_module, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo vert_stage{};
    vert_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vert_stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vert_stage.module = vert_module;
    vert_stage.pName = "main";

    VkPipelineShaderStageCreateInfo frag_stage{};
    frag_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    frag_stage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    frag_stage.module = frag_module;
    frag_stage.pName = "main";

    VkPipelineShaderStageCreateInfo shader_stages[] = {vert_stage, frag_stage};

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkVertexInputBindingDescription binding_desc{};
    binding_desc.binding = 0;
    binding_desc.stride = sizeof(float) * 2; // quad vertex (xy)
    binding_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attr_desc{};
    attr_desc.location = 0;
    attr_desc.binding = 0;
    attr_desc.format = VK_FORMAT_R32G32_SFLOAT;
    attr_desc.offset = 0;
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &binding_desc;
    vertex_input.vertexAttributeDescriptionCount = 1;
    vertex_input.pVertexAttributeDescriptions = &attr_desc;

    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    input_assembly.primitiveRestartEnable = VK_FALSE;

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(swapchain_extent_.width);
    viewport.height = static_cast<float>(swapchain_extent_.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = swapchain_extent_;

    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.pViewports = &viewport;
    viewport_state.scissorCount = 1;
    viewport_state.pScissors = &scissor;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE; // billboards always face the camera
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_FALSE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.sampleShadingEnable = VK_FALSE;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState color_blend_attachment{};
    color_blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    color_blend_attachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo color_blending{};
    color_blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    color_blending.logicOpEnable = VK_FALSE;
    color_blending.attachmentCount = 1;
    color_blending.pAttachments = &color_blend_attachment;

    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &descriptor_set_layout_;
    VkPushConstantRange push_constant{};
    push_constant.offset = 0;
    push_constant.size = sizeof(camera_params_);
    push_constant.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push_constant;

    if (vkCreatePipelineLayout(device_, &pipeline_layout_info, nullptr, &pipeline_layout_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create pipeline layout.\n";
        vkDestroyShaderModule(device_, vert_module, nullptr);
        vkDestroyShaderModule(device_, frag_module, nullptr);
        return false;
    }

    VkGraphicsPipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeline_info.stageCount = 2;
    pipeline_info.pStages = shader_stages;
    pipeline_info.pVertexInputState = &vertex_input;
    pipeline_info.pInputAssemblyState = &input_assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &rasterizer;
    pipeline_info.pMultisampleState = &multisampling;
    pipeline_info.pDepthStencilState = nullptr;
    pipeline_info.pColorBlendState = &color_blending;
    pipeline_info.layout = pipeline_layout_;
    pipeline_info.renderPass = render_pass_;
    pipeline_info.subpass = 0;

    if (vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &graphics_pipeline_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create graphics pipeline.\n";
        vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        pipeline_layout_ = VK_NULL_HANDLE;
        vkDestroyShaderModule(device_, vert_module, nullptr);
        vkDestroyShaderModule(device_, frag_module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, vert_module, nullptr);
    vkDestroyShaderModule(device_, frag_module, nullptr);
    return true;
}

bool VulkanContext::create_compute_pipeline()
{
    // Compute shader to update positions/velocities
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto comp_code = read_file((shader_dir / "particle_update.comp.spv").string());
    if (comp_code.empty())
    {
        std::cerr << "Failed to load compute shader SPIR-V from " << shader_dir << "\n";
        return false;
    }

    VkShaderModule comp_module = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = comp_code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(comp_code.data());
    if (vkCreateShaderModule(device_, &info, nullptr, &comp_module) != VK_SUCCESS)
    {
        std::cerr << "Failed to create compute shader module.\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = comp_module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(float) * 3; // dt, gravity, bounds

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;

    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &compute_pipeline_layout_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create compute pipeline layout.\n";
        vkDestroyShaderModule(device_, comp_module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = stage;
    pipeline_info.layout = compute_pipeline_layout_;

    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &compute_pipeline_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create compute pipeline.\n";
        vkDestroyShaderModule(device_, comp_module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, comp_module, nullptr);
    return true;
}

bool VulkanContext::create_reorder_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "reorder.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &reorder_set_layout_;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &reorder_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = reorder_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &reorder_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_reorder_vel_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "reorder_vel.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &reorder_vel_set_layout_;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &reorder_vel_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = reorder_vel_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &reorder_vel_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}
bool VulkanContext::create_count_sort_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "count_sort.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(uint32_t) * 5;

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &count_sort_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &count_sort_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = count_sort_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &count_sort_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_scan_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "scan.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(uint32_t) * 2;

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &scan_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &scan_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = scan_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &scan_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_hash_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "hash_keys.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(float) + sizeof(uint32_t);

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &hash_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &hash_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = hash_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &hash_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_density_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "density.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(float) * 3 + sizeof(uint32_t); // smoothingRadius, K2, K3, maxKey

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &density_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &density_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = density_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &density_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_pressure_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "pressure.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(float) * 8 + sizeof(uint32_t); // params pack + maxKey

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &pressure_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &pressure_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = pressure_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &pressure_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_external_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "external_forces.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(float) * 2; // dt, gravity

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &external_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = external_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &external_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_viscosity_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "viscosity.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(float) * 3 + sizeof(uint32_t); // smoothingRadius, viscosityStrength, dt, maxKey

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &pressure_set_layout_; // positions/vel/keys/offsets
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &viscosity_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = viscosity_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &viscosity_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_copyback_vel_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "copyback_vel.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    // Reuse the same layout as the reorder velocity pipeline (bindings: velIn, sortedIdx, velOut)
    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = reorder_vel_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &copyback_vel_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}

bool VulkanContext::create_integrate_pipeline()
{
    std::filesystem::path shader_dir = std::filesystem::path(FLUID_SHADER_DIR);
    auto code = read_file((shader_dir / "integrate.comp.spv").string());
    if (code.empty()) return false;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(float) * 4; // dt, bounds, damping, maxSpeed

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_set_layout_;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &integrate_pipeline_layout_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = integrate_pipeline_layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe, nullptr, &integrate_pipeline_) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device_, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device_, module, nullptr);
    return true;
}
void VulkanContext::destroy_pipeline()
{
    if (graphics_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, graphics_pipeline_, nullptr);
        graphics_pipeline_ = VK_NULL_HANDLE;
    }
    if (pipeline_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        pipeline_layout_ = VK_NULL_HANDLE;
    }
    if (compute_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, compute_pipeline_, nullptr);
        compute_pipeline_ = VK_NULL_HANDLE;
    }
    if (compute_pipeline_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device_, compute_pipeline_layout_, nullptr);
        compute_pipeline_layout_ = VK_NULL_HANDLE;
    }
    if (density_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, density_pipeline_, nullptr);
        density_pipeline_ = VK_NULL_HANDLE;
    }
    if (density_pipeline_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device_, density_pipeline_layout_, nullptr);
        density_pipeline_layout_ = VK_NULL_HANDLE;
    }
    if (pressure_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, pressure_pipeline_, nullptr);
        pressure_pipeline_ = VK_NULL_HANDLE;
    }
    if (copyback_vel_pipeline_ != VK_NULL_HANDLE)
    {
        vkDestroyPipeline(device_, copyback_vel_pipeline_, nullptr);
        copyback_vel_pipeline_ = VK_NULL_HANDLE;
    }
    if (pressure_pipeline_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyPipelineLayout(device_, pressure_pipeline_layout_, nullptr);
        pressure_pipeline_layout_ = VK_NULL_HANDLE;
    }
}

bool VulkanContext::create_framebuffers()
{
    swapchain_framebuffers_.resize(swapchain_image_views_.size());
    for (size_t i = 0; i < swapchain_image_views_.size(); ++i)
    {
        VkImageView attachments[] = {swapchain_image_views_[i]};

        VkFramebufferCreateInfo fb_info{};
        fb_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fb_info.renderPass = render_pass_;
        fb_info.attachmentCount = 1;
        fb_info.pAttachments = attachments;
        fb_info.width = swapchain_extent_.width;
        fb_info.height = swapchain_extent_.height;
        fb_info.layers = 1;

        if (vkCreateFramebuffer(device_, &fb_info, nullptr, &swapchain_framebuffers_[i]) != VK_SUCCESS)
        {
            std::cerr << "vkCreateFramebuffer failed.\n";
            return false;
        }
    }
    return true;
}

bool VulkanContext::create_command_pool()
{
    QueueFamilyIndices indices = find_queue_families(physical_device_);

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = indices.graphics_family.value();
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

    if (vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_) != VK_SUCCESS)
    {
        std::cerr << "vkCreateCommandPool failed.\n";
        return false;
    }
    return true;
}

bool VulkanContext::create_command_buffers()
{
    if (command_buffers_.size() != swapchain_framebuffers_.size())
    {
        command_buffers_.resize(swapchain_framebuffers_.size());
    }

    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = command_pool_;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = static_cast<uint32_t>(command_buffers_.size());

    if (vkAllocateCommandBuffers(device_, &alloc_info, command_buffers_.data()) != VK_SUCCESS)
    {
        std::cerr << "vkAllocateCommandBuffers failed.\n";
        return false;
    }

    return true;
}

bool VulkanContext::create_sync_objects()
{
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    if (vkCreateSemaphore(device_, &semaphore_info, nullptr, &image_available_semaphore_) != VK_SUCCESS ||
        vkCreateSemaphore(device_, &semaphore_info, nullptr, &render_finished_semaphore_) != VK_SUCCESS ||
        vkCreateFence(device_, &fence_info, nullptr, &in_flight_fence_) != VK_SUCCESS)
    {
        std::cerr << "Failed to create sync objects.\n";
        return false;
    }
    return true;
}

void VulkanContext::record_command_buffer(VkCommandBuffer buffer, uint32_t image_index, const VkClearColorValue& clear_color, float delta_time, ImDrawData* imgui_draw)
{
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    vkBeginCommandBuffer(buffer, &begin_info);

    VkRenderPassBeginInfo render_pass_info{};
    render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_info.renderPass = render_pass_;
    render_pass_info.framebuffer = swapchain_framebuffers_[image_index];
    render_pass_info.renderArea.offset = {0, 0};
    render_pass_info.renderArea.extent = swapchain_extent_;

    VkClearValue clear_value{};
    clear_value.color = clear_color;
    render_pass_info.clearValueCount = 1;
    render_pass_info.pClearValues = &clear_value;

    float sim_dt = delta_time * sim_time_scale_;
    if (delta_time > 0.0f && sim_dt > 0.0f)
    {
        uint32_t group_count = (particle_count_ + 255) / 256;
        uint32_t sort_groups = (std::max(particle_count_, bucket_count_) + 255) / 256;

        // --- External forces first (gravity) ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, external_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, external_pipeline_layout_, 0, 1, &descriptor_set_sim_, 0, nullptr);
        struct { float dt; float gravity; } ext_pc{sim_dt, sim_gravity_};
        vkCmdPushConstants(buffer, external_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ext_pc), &ext_pc);
        vkCmdDispatch(buffer, group_count, 1, 1);

        VkMemoryBarrier external_barrier{};
        external_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        external_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        external_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &external_barrier, 0, nullptr, 0, nullptr);

        // --- Hash keys ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hash_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hash_pipeline_layout_, 0, 1, &hash_set_, 0, nullptr);
        struct { float cell; uint32_t maxKey; } hash_pc{sim_smoothing_radius_, bucket_count_};
        vkCmdPushConstants(buffer, hash_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hash_pc), &hash_pc);
        vkCmdDispatch(buffer, group_count, 1, 1);

        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);

        // --- Clear counts ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, count_sort_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, count_sort_pipeline_layout_, 0, 1, &count_sort_set_, 0, nullptr);
        struct { uint32_t num; uint32_t buckets; uint32_t pass; uint32_t offsBase; uint32_t countsBase; } sort_pc{
            particle_count_, bucket_count_, 0, 0, 0};
        vkCmdPushConstants(buffer, count_sort_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sort_pc), &sort_pc);
        vkCmdDispatch(buffer, sort_groups, 1, 1);

        VkMemoryBarrier clear_to_count{};
        clear_to_count.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        clear_to_count.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        clear_to_count.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &clear_to_count, 0, nullptr, 0, nullptr);

        // --- Count ---
        sort_pc.pass = 1;
        vkCmdPushConstants(buffer, count_sort_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sort_pc), &sort_pc);
        vkCmdDispatch(buffer, sort_groups, 1, 1);

        VkBufferMemoryBarrier count_to_offsets{};
        count_to_offsets.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        count_to_offsets.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        count_to_offsets.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        count_to_offsets.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        count_to_offsets.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        count_to_offsets.buffer = counts_buffer_;
        count_to_offsets.offset = 0;
        count_to_offsets.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 1, &count_to_offsets, 0, nullptr);

        // --- Copy counts into offsets for scan ---
        VkBufferCopy copy_region{};
        copy_region.srcOffset = 0;
        copy_region.dstOffset = 0;
        copy_region.size = sizeof(uint32_t) * bucket_count_;
        vkCmdCopyBuffer(buffer, counts_buffer_, offsets_buffer_, 1, &copy_region);

        VkBufferMemoryBarrier offsets_to_scan{};
        offsets_to_scan.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        offsets_to_scan.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        offsets_to_scan.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        offsets_to_scan.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        offsets_to_scan.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        offsets_to_scan.buffer = offsets_buffer_;
        offsets_to_scan.offset = 0;
        offsets_to_scan.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &offsets_to_scan, 0, nullptr);

        // --- Scan offsets (block scan then combine) ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, scan_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, scan_pipeline_layout_, 0, 1, &scan_set_, 0, nullptr);
        struct { uint32_t itemCount; uint32_t pass; } scan_pc{bucket_count_, 0};
        uint32_t scan_groups = (bucket_count_ + 511) / 512;
        vkCmdPushConstants(buffer, scan_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scan_pc), &scan_pc);
        vkCmdDispatch(buffer, scan_groups, 1, 1);

        VkMemoryBarrier scan_block_barrier{};
        scan_block_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        scan_block_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        scan_block_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &scan_block_barrier, 0, nullptr, 0, nullptr);

        // combine
        scan_pc.pass = 1;
        vkCmdPushConstants(buffer, scan_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scan_pc), &scan_pc);
        vkCmdDispatch(buffer, scan_groups, 1, 1);

        // Make scanned offsets visible to scatter
        VkBufferMemoryBarrier offsets_ready{};
        offsets_ready.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        offsets_ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        offsets_ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        offsets_ready.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        offsets_ready.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        offsets_ready.buffer = offsets_buffer_;
        offsets_ready.offset = 0;
        offsets_ready.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &offsets_ready, 0, nullptr);

        // Reset counts to zero before scatter; offsets hold prefix sums
        vkCmdFillBuffer(buffer, counts_buffer_, 0, VK_WHOLE_SIZE, 0);
        VkBufferMemoryBarrier counts_zeroed{};
        counts_zeroed.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        counts_zeroed.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        counts_zeroed.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        counts_zeroed.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        counts_zeroed.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        counts_zeroed.buffer = counts_buffer_;
        counts_zeroed.offset = 0;
        counts_zeroed.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &counts_zeroed, 0, nullptr);

        // --- Scatter ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, count_sort_pipeline_);
        sort_pc.pass = 2;
        vkCmdPushConstants(buffer, count_sort_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sort_pc), &sort_pc);
        vkCmdDispatch(buffer, group_count, 1, 1);

        VkBufferMemoryBarrier scatter_out_barrier{};
        scatter_out_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        scatter_out_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        scatter_out_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        scatter_out_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        scatter_out_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        scatter_out_barrier.buffer = sorted_indices_buffer_;
        scatter_out_barrier.offset = 0;
        scatter_out_barrier.size = VK_WHOLE_SIZE;
        VkBufferMemoryBarrier scatter_out_barrier2 = scatter_out_barrier;
        scatter_out_barrier2.buffer = sorted_keys_buffer_;
        VkBufferMemoryBarrier scatter_out_barrier3 = scatter_out_barrier;
        scatter_out_barrier3.buffer = counts_buffer_; // counts now hold post-scatter counters
        VkBufferMemoryBarrier barriers[] = {scatter_out_barrier, scatter_out_barrier2, scatter_out_barrier3};
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 3, barriers, 0, nullptr);

        // --- Reorder positions ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, reorder_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, reorder_pipeline_layout_, 0, 1, &reorder_set_, 0, nullptr);
        vkCmdDispatch(buffer, group_count, 1, 1);

        // Reorder velocities
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, reorder_vel_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, reorder_vel_pipeline_layout_, 0, 1, &reorder_vel_set_, 0, nullptr);
        vkCmdDispatch(buffer, group_count, 1, 1);

        VkMemoryBarrier barrier_reorder{};
        barrier_reorder.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier_reorder.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier_reorder.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier_reorder, 0, nullptr, 0, nullptr);

        // --- Density ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, density_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, density_pipeline_layout_, 0, 1, &density_set_, 0, nullptr);
        float r = sim_smoothing_radius_;
        struct { float r; float k2; float k3; uint32_t maxKey; } density_pc{
            r,
            static_cast<float>(15.0f / (2 * 3.1415926f * std::pow(r, 5))),
            static_cast<float>(15.0f / (3.1415926f * std::pow(r, 6))),
            bucket_count_};
        vkCmdPushConstants(buffer, density_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(density_pc), &density_pc);
        vkCmdDispatch(buffer, group_count, 1, 1);

        VkMemoryBarrier dens_barrier{};
        dens_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        dens_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        dens_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dens_barrier, 0, nullptr, 0, nullptr);

        // --- Pressure ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pressure_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pressure_pipeline_layout_, 0, 1, &pressure_set_, 0, nullptr);
        struct { float smoothingRadius, targetDensity, pressureMul, nearPressureMul, dt, collisionDamp, K2grad, K3grad; uint32_t maxKey; } press_pc{
            sim_smoothing_radius_, sim_target_density_, sim_pressure_mul_, sim_near_pressure_mul_, sim_dt, sim_collision_damping_,
            static_cast<float>(15.0f / (3.1415926f * std::pow(sim_smoothing_radius_, 5))),
            static_cast<float>(45.0f / (3.1415926f * std::pow(sim_smoothing_radius_, 6))),
            bucket_count_};
        vkCmdPushConstants(buffer, pressure_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(press_pc), &press_pc);
        vkCmdDispatch(buffer, group_count, 1, 1);

        // --- Viscosity ---
        if (sim_viscosity_strength_ != 0.0f)
        {
            VkMemoryBarrier pressure_to_visc{};
            pressure_to_visc.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            pressure_to_visc.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            pressure_to_visc.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(buffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &pressure_to_visc, 0, nullptr, 0, nullptr);

            vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, viscosity_pipeline_);
            vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, viscosity_pipeline_layout_, 0, 1, &pressure_set_, 0, nullptr);
            struct { float smoothingRadius; float viscosityStrength; float dt; uint32_t maxKey; } visc_pc{sim_smoothing_radius_, sim_viscosity_strength_, sim_dt, bucket_count_};
            vkCmdPushConstants(buffer, viscosity_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(visc_pc), &visc_pc);
            vkCmdDispatch(buffer, group_count, 1, 1);
        }

        // Scatter sorted velocities back to canonical order for downstream compute stages
        VkMemoryBarrier visc_to_copyback{};
        visc_to_copyback.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        visc_to_copyback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        visc_to_copyback.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &visc_to_copyback, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, copyback_vel_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, reorder_vel_pipeline_layout_, 0, 1, &copyback_vel_set_, 0, nullptr);
        vkCmdDispatch(buffer, group_count, 1, 1);

        VkMemoryBarrier barrier_reorder2{};
        barrier_reorder2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier_reorder2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier_reorder2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             0, 1, &barrier_reorder2, 0, nullptr, 0, nullptr);

        // --- Integrate positions with collisions ---
        vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, integrate_pipeline_);
        vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_COMPUTE, integrate_pipeline_layout_, 0, 1, &descriptor_set_sim_, 0, nullptr);
        struct { float dt; float bounds; float damping; float maxSpeed; } integ_pc{sim_dt, sim_bounds_, sim_collision_damping_, sim_max_speed_};
        vkCmdPushConstants(buffer, integrate_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(integ_pc), &integ_pc);
        vkCmdDispatch(buffer, group_count, 1, 1);

        // Copy canonical (unsorted) to reordered for rendering and next density/pressure
        VkBufferMemoryBarrier pre_copy[2]{};
        pre_copy[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        pre_copy[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        pre_copy[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pre_copy[0].buffer = particle_buffer_;
        pre_copy[0].offset = 0;
        pre_copy[0].size = VK_WHOLE_SIZE;

        pre_copy[1] = pre_copy[0];
        pre_copy[1].buffer = velocity_buffer_;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 2, pre_copy, 0, nullptr);

        VkBufferCopy pos_copy{};
        pos_copy.size = sizeof(float) * 4 * particle_count_;
        vkCmdCopyBuffer(buffer, particle_buffer_, reordered_positions_buffer_, 1, &pos_copy);

        VkBufferCopy vel_copy{};
        vel_copy.size = sizeof(float) * 4 * particle_count_;
        vkCmdCopyBuffer(buffer, velocity_buffer_, reordered_velocities_buffer_, 1, &vel_copy);

        VkBufferMemoryBarrier post_copy[2]{};
        post_copy[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        post_copy[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_copy[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        post_copy[0].buffer = reordered_positions_buffer_;
        post_copy[0].offset = 0;
        post_copy[0].size = VK_WHOLE_SIZE;

        post_copy[1] = post_copy[0];
        post_copy[1].buffer = reordered_velocities_buffer_;
        vkCmdPipelineBarrier(buffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 2, post_copy, 0, nullptr);

        // Barrier to make compute writes visible to graphics vertex shader reads
        VkMemoryBarrier barrier_gfx{};
        barrier_gfx.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier_gfx.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier_gfx.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             0, 1, &barrier_gfx, 0, nullptr, 0, nullptr);
    }

    vkCmdBeginRenderPass(buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline_);
    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(buffer, 0, 1, &quad_vertex_buffer_, offsets);
    vkCmdBindDescriptorSets(buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1, &descriptor_set_, 0, nullptr);
    vkCmdPushConstants(buffer, pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(camera_params_), &camera_params_);
    vkCmdDraw(buffer, 4, particle_count_, 0, 0);
#if FLUID_HAS_IMGUI
    if (imgui_initialized_ && imgui_draw)
    {
        ImGui_ImplVulkan_RenderDrawData(imgui_draw, buffer);
    }
#endif
    vkCmdEndRenderPass(buffer);
    vkEndCommandBuffer(buffer);
}

void VulkanContext::draw_frame(const VkClearColorValue& clear_color, float delta_time, ImDrawData* imgui_draw, float real_delta_time, bool log_this_frame)
{
    float log_dt = (log_this_frame && real_delta_time > 0.0f) ? real_delta_time : -1.0f;
    vkWaitForFences(device_, 1, &in_flight_fence_, VK_TRUE, UINT64_MAX);
    vkResetFences(device_, 1, &in_flight_fence_);

    if (log_dt > 0.0f && debug_log_particles_ && debug_log_time_remaining_ > 0.0f && particle_count_ <= 2 && delta_time > 0.0f)
    {
        debug_log_time_remaining_ = std::max(0.0f, debug_log_time_remaining_ - log_dt);
        debug_log_elapsed_ += log_dt;
        std::ios_base::openmode mode = debug_log_truncate_next_ ? std::ios::trunc : std::ios::app;
        debug_log_truncate_next_ = false;
        std::ofstream log(debug_log_path_, mode);
        if (!log)
        {
            std::cerr << "Failed to open debug log file: " << debug_log_path_ << "\n";
            debug_log_particles_ = false;
        }
        else
        {
            if (debug_log_truncate_next_)
            {
                // Initialize sorted buffers with a CPU sentinel to verify visibility
                auto write_sentinel = [&](VkDeviceMemory mem) {
                    void* mapped = nullptr;
                    if (vkMapMemory(device_, mem, 0, particle_count_ * sizeof(uint32_t), 0, &mapped) == VK_SUCCESS)
                    {
                        uint32_t* u = static_cast<uint32_t*>(mapped);
                        for (uint32_t i = 0; i < particle_count_; ++i) u[i] = 0xCAFEBABEu;
                        vkUnmapMemory(device_, mem);
                    }
                };
                write_sentinel(sorted_keys_memory_);
                write_sentinel(sorted_indices_memory_);
            }
            auto dump_buf = [&](VkDeviceMemory mem, const char* label, uint32_t stride = 4) {
                void* mapped = nullptr;
                if (vkMapMemory(device_, mem, 0, particle_count_ * 4 * sizeof(float), 0, &mapped) == VK_SUCCESS)
                {
                    const float* f = static_cast<const float*>(mapped);
                    for (uint32_t i = 0; i < particle_count_; ++i)
                    {
                        log.setf(std::ios::fixed);
                        log << std::setprecision(8)
                            << label << " p" << i << ": (" << f[i * stride + 0] << ", " << f[i * stride + 1] << ", " << f[i * stride + 2] << ")\n";
                    }
                    vkUnmapMemory(device_, mem);
                }
            };
            log << "t=" << debug_log_elapsed_
                << " sim_dt=" << delta_time
                << " real_dt=" << log_dt
                << " count=" << particle_count_
                << " gravity=" << sim_gravity_
                << " time_scale=" << sim_time_scale_
                << "\n";
            dump_buf(particle_buffer_memory_, "[pos_canon]");
            dump_buf(velocity_buffer_memory_, "[vel_canon]");
            dump_buf(reordered_positions_memory_, "[pos_sorted]");
            dump_buf(reordered_velocities_memory_, "[vel_sorted]");
            if (debug_log_buffers_)
            {
                auto dump_uints = [&](VkDeviceMemory mem, const char* label, uint32_t max) {
                    void* mapped = nullptr;
                    if (vkMapMemory(device_, mem, 0, max * sizeof(uint32_t), 0, &mapped) == VK_SUCCESS)
                    {
                        const uint32_t* u = static_cast<const uint32_t*>(mapped);
                        log << label;
                        for (uint32_t i = 0; i < max; ++i)
                        {
                            log << (i == 0 ? " " : ",") << u[i];
                        }
                        log << "\n";
                        vkUnmapMemory(device_, mem);
                    }
                };
                dump_uints(hash_keys_memory_, "[hash_keys]", particle_count_);
                dump_uints(sorted_keys_memory_, "[sorted_keys]", particle_count_);
                dump_uints(sorted_indices_memory_, "[sorted_indices]", particle_count_);
                // Log first few buckets and also buckets for current keys if available
                uint32_t bucket_dump = std::min<uint32_t>(bucket_count_, 8);
                dump_uints(offsets_memory_, "[offsets_head]", bucket_dump);
                dump_uints(counts_memory_, "[counts_head]", bucket_dump);
                // Log specific buckets for the two particles to see offsets/counts at their keys
                uint32_t keyA = 0, keyB = 0;
                {
                    void* mapped = nullptr;
                    if (vkMapMemory(device_, hash_keys_memory_, 0, particle_count_ * sizeof(uint32_t), 0, &mapped) == VK_SUCCESS)
                    {
                        const uint32_t* u = static_cast<const uint32_t*>(mapped);
                        if (particle_count_ > 0) keyA = u[0];
                        if (particle_count_ > 1) keyB = u[1];
                        vkUnmapMemory(device_, hash_keys_memory_);
                    }
                }
                auto dump_bucket = [&](VkDeviceMemory mem, const char* label, uint32_t idx) {
                    void* mapped = nullptr;
                    if (vkMapMemory(device_, mem, idx * sizeof(uint32_t), sizeof(uint32_t), 0, &mapped) == VK_SUCCESS)
                    {
                        uint32_t val = *static_cast<const uint32_t*>(mapped);
                        log << label << "[" << idx << "] " << val << "\n";
                        vkUnmapMemory(device_, mem);
                    }
                };
                dump_bucket(offsets_memory_, "[offsets_at_key0]", keyA);
                dump_bucket(offsets_memory_, "[offsets_at_key1]", keyB);
                dump_bucket(counts_memory_, "[counts_at_key0]", keyA);
                dump_bucket(counts_memory_, "[counts_at_key1]", keyB);
            }
            log << "---\n";
        }
        if (debug_log_time_remaining_ <= 0.0f)
        {
            debug_log_particles_ = false;
        }
    }

    uint32_t image_index = 0;
    VkResult acquire = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, image_available_semaphore_, VK_NULL_HANDLE, &image_index);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR)
    {
        recreate_swapchain();
        return;
    }
    else if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR)
    {
        std::cerr << "vkAcquireNextImageKHR failed.\n";
        return;
    }

    vkResetCommandBuffer(command_buffers_[image_index], 0);
    record_command_buffer(command_buffers_[image_index], image_index, clear_color, delta_time, imgui_draw);

    VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.waitSemaphoreCount = 1;
    submit_info.pWaitSemaphores = &image_available_semaphore_;
    submit_info.pWaitDstStageMask = wait_stages;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffers_[image_index];
    submit_info.signalSemaphoreCount = 1;
    submit_info.pSignalSemaphores = &render_finished_semaphore_;

    if (vkQueueSubmit(graphics_queue_, 1, &submit_info, in_flight_fence_) != VK_SUCCESS)
    {
        std::cerr << "vkQueueSubmit failed.\n";
        return;
    }

    VkPresentInfoKHR present_info{};
    present_info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present_info.waitSemaphoreCount = 1;
    present_info.pWaitSemaphores = &render_finished_semaphore_;
    present_info.swapchainCount = 1;
    present_info.pSwapchains = &swapchain_;
    present_info.pImageIndices = &image_index;

    VkResult present = vkQueuePresentKHR(present_queue_, &present_info);
    if (present == VK_ERROR_OUT_OF_DATE_KHR || present == VK_SUBOPTIMAL_KHR || framebuffer_resized_)
    {
        framebuffer_resized_ = false;
        recreate_swapchain();
    }
    else if (present != VK_SUCCESS)
    {
        std::cerr << "vkQueuePresentKHR failed.\n";
    }
}

void VulkanContext::cleanup_swapchain()
{
#if FLUID_HAS_IMGUI
    if (imgui_initialized_ && imgui_layer_ptr_)
    {
        imgui_layer_ptr_->on_swapchain_cleanup();
    }
#endif
    for (auto fb : swapchain_framebuffers_)
    {
        vkDestroyFramebuffer(device_, fb, nullptr);
    }
    swapchain_framebuffers_.clear();

    if (!command_buffers_.empty() && command_pool_ != VK_NULL_HANDLE)
    {
        vkFreeCommandBuffers(device_, command_pool_, static_cast<uint32_t>(command_buffers_.size()), command_buffers_.data());
        command_buffers_.clear();
    }

    if (render_pass_ != VK_NULL_HANDLE)
    {
        vkDestroyRenderPass(device_, render_pass_, nullptr);
        render_pass_ = VK_NULL_HANDLE;
    }

    destroy_pipeline();

    if (descriptor_set_layout_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorSetLayout(device_, descriptor_set_layout_, nullptr);
        descriptor_set_layout_ = VK_NULL_HANDLE;
    }
    if (descriptor_pool_ != VK_NULL_HANDLE)
    {
        vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
        descriptor_pool_ = VK_NULL_HANDLE;
    }

    for (auto view : swapchain_image_views_)
    {
        vkDestroyImageView(device_, view, nullptr);
    }
    swapchain_image_views_.clear();

    if (swapchain_ != VK_NULL_HANDLE)
    {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

void VulkanContext::recreate_swapchain()
{
    int w = 0, h = 0;
    SDL_GetWindowSize(window_, &w, &h);
    if (w == 0 || h == 0)
    {
        // Minimized; skip until restored.
        return;
    }

    vkDeviceWaitIdle(device_);
    cleanup_swapchain();

    create_swapchain();
    create_image_views();
    create_render_pass();
    create_graphics_pipeline();
    create_compute_pipeline();
    create_hash_pipeline();
    create_count_sort_pipeline();
    create_scan_pipeline();
    create_reorder_pipeline();
    create_reorder_vel_pipeline();
    create_copyback_vel_pipeline();
    create_density_pipeline();
    create_pressure_pipeline();
    create_external_pipeline();
    create_viscosity_pipeline();
    create_integrate_pipeline();
    // Recreate sort pipelines if needed (they're independent of swapchain)
    // (No-op if they already exist)
    create_framebuffers();
    create_command_buffers();
#if FLUID_HAS_IMGUI
    if (imgui_initialized_ && imgui_layer_ptr_)
    {
        imgui_layer_ptr_->on_swapchain_recreated();
    }
#endif
}
