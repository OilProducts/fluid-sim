#include "pipeline_builder.h"

#include <fstream>

#ifndef FLUID_SHADER_DIR
#define FLUID_SHADER_DIR ""
#endif

namespace shader_util
{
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

std::filesystem::path shader_root()
{
    return std::filesystem::path(FLUID_SHADER_DIR);
}

VkShaderModule create_shader_module(VkDevice device, const std::vector<char>& code)
{
    if (code.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS)
    {
        return VK_NULL_HANDLE;
    }
    return module;
}

bool build_compute_pipeline(VkDevice device,
                            const std::filesystem::path& shader_dir,
                            const char* shader_file,
                            VkDescriptorSetLayout set_layout,
                            uint32_t push_constant_size,
                            VkPipelineLayout& out_layout,
                            VkPipeline& out_pipeline)
{
    auto code = read_file((shader_dir / shader_file).string());
    if (code.empty()) return false;

    VkShaderModule module = create_shader_module(device, code);
    if (module == VK_NULL_HANDLE) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = push_constant_size;

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = set_layout != VK_NULL_HANDLE ? 1u : 0u;
    layout_info.pSetLayouts = set_layout != VK_NULL_HANDLE ? &set_layout : nullptr;
    layout_info.pushConstantRangeCount = push_constant_size > 0 ? 1u : 0u;
    layout_info.pPushConstantRanges = push_constant_size > 0 ? &push : nullptr;

    if (vkCreatePipelineLayout(device, &layout_info, nullptr, &out_layout) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device, module, nullptr);
        return false;
    }

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = out_layout;

    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipe, nullptr, &out_pipeline) != VK_SUCCESS)
    {
        vkDestroyPipelineLayout(device, out_layout, nullptr);
        out_layout = VK_NULL_HANDLE;
        vkDestroyShaderModule(device, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device, module, nullptr);
    return true;
}

bool build_compute_pipeline_with_layout(VkDevice device,
                                        const std::filesystem::path& shader_dir,
                                        const char* shader_file,
                                        VkPipelineLayout layout,
                                        VkPipeline& out_pipeline)
{
    auto code = read_file((shader_dir / shader_file).string());
    if (code.empty() || layout == VK_NULL_HANDLE) return false;

    VkShaderModule module = create_shader_module(device, code);
    if (module == VK_NULL_HANDLE) return false;

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkComputePipelineCreateInfo pipe{};
    pipe.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage = stage;
    pipe.layout = layout;

    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipe, nullptr, &out_pipeline) != VK_SUCCESS)
    {
        vkDestroyShaderModule(device, module, nullptr);
        return false;
    }

    vkDestroyShaderModule(device, module, nullptr);
    return true;
}
} // namespace shader_util
