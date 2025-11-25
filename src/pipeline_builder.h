#pragma once

#include <filesystem>
#include <vector>
#include <vulkan/vulkan.h>

namespace shader_util
{
// Read a binary file (SPIR-V).
std::vector<char> read_file(const std::string& filename);

// Directory where shaders are emitted (CMake defines FLUID_SHADER_DIR).
std::filesystem::path shader_root();

VkShaderModule create_shader_module(VkDevice device, const std::vector<char>& code);

// Build a compute pipeline, creating a pipeline layout that uses the provided descriptor set layout and push-constant size.
bool build_compute_pipeline(VkDevice device,
                            const std::filesystem::path& shader_dir,
                            const char* shader_file,
                            VkDescriptorSetLayout set_layout,
                            uint32_t push_constant_size,
                            VkPipelineLayout& out_layout,
                            VkPipeline& out_pipeline);

// Build a compute pipeline reusing an existing pipeline layout (e.g., when multiple shaders share the layout).
bool build_compute_pipeline_with_layout(VkDevice device,
                                        const std::filesystem::path& shader_dir,
                                        const char* shader_file,
                                        VkPipelineLayout layout,
                                        VkPipeline& out_pipeline);
} // namespace shader_util
