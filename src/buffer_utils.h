#pragma once

#include <vulkan/vulkan.h>

namespace buffer_util
{
uint32_t find_memory_type(VkPhysicalDevice physical_device, uint32_t type_filter, VkMemoryPropertyFlags properties);

bool create_buffer(VkDevice device,
                   VkPhysicalDevice physical_device,
                   VkDeviceSize size,
                   VkBufferUsageFlags usage,
                   VkMemoryPropertyFlags properties,
                   VkBuffer& out_buffer,
                   VkDeviceMemory& out_memory);
} // namespace buffer_util
