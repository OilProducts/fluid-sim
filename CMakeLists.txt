cmake_minimum_required(VERSION 3.23)

project(fluid_sim_vulkan LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

option(FLUID_USE_IMGUI "Build with Dear ImGui UI layer" ON)
option(FLUID_BUNDLE_SDL3 "Download/build SDL3 locally if not found on the system" ON)
option(FLUID_ENABLE_VULKAN "Enable Vulkan-based renderer" ON)

include(FetchContent)

if(FLUID_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    if(NOT Vulkan_FOUND)
        message(FATAL_ERROR "Vulkan SDK not found; install it or disable FLUID_ENABLE_VULKAN.")
    endif()
endif()

# SDL3: try system package, otherwise fetch locally
find_package(SDL3 QUIET CONFIG)
if(NOT SDL3_FOUND)
    if(NOT FLUID_BUNDLE_SDL3)
        message(FATAL_ERROR "SDL3 not found. Set SDL3_DIR or enable FLUID_BUNDLE_SDL3 to fetch it.")
    endif()
    set(SDL_SHARED OFF CACHE BOOL "Build SDL3 shared library" FORCE)
    set(SDL_STATIC ON CACHE BOOL "Build SDL3 static library" FORCE)
    set(SDL_TEST_LIBRARY OFF CACHE BOOL "Disable SDL3 test library" FORCE)
    set(SDL_DISABLE_INSTALL ON CACHE BOOL "Disable SDL3 install" FORCE)
    # Ensure desktop video backends are enabled when available
    set(SDL_X11 ON CACHE BOOL "Enable X11 video driver" FORCE)
    set(SDL_WAYLAND ON CACHE BOOL "Enable Wayland video driver" FORCE)
    FetchContent_Declare(
        SDL3
        GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
        GIT_TAG release-3.2.26
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(SDL3)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Place build outputs under bin/ and lib/ inside the build tree (works for single- and multi-config generators).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
if(CMAKE_CONFIGURATION_TYPES)
    foreach(CONFIG ${CMAKE_CONFIGURATION_TYPES})
        string(TOUPPER "${CONFIG}" CONFIG_UPPER)
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG_UPPER} "${CMAKE_BINARY_DIR}/bin")
        set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG_UPPER} "${CMAKE_BINARY_DIR}/lib")
        set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CONFIG_UPPER} "${CMAKE_BINARY_DIR}/lib")
    endforeach()
endif()

add_executable(fluid_sim_vulkan
    src/main.cpp
    src/app.cpp
    src/vulkan_context.cpp
    src/buffer_utils.cpp
    src/pipeline_builder.cpp
    src/imgui_layer.cpp
)

target_include_directories(fluid_sim_vulkan
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_link_libraries(fluid_sim_vulkan
    PRIVATE
        Vulkan::Vulkan
        SDL3::SDL3
)

if(FLUID_USE_IMGUI)
    FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG v1.91.0-docking
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(imgui)
    add_library(imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
    )
    target_include_directories(imgui PUBLIC
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
    )
    target_link_libraries(imgui PUBLIC Vulkan::Vulkan SDL3::SDL3)
    target_compile_definitions(imgui PUBLIC IMGUI_ENABLE_SDL3 SDL_ENABLE_OLD_NAMES)
    target_link_libraries(fluid_sim_vulkan PRIVATE imgui)
    target_compile_definitions(fluid_sim_vulkan PRIVATE FLUID_HAS_IMGUI=1)
else()
    target_compile_definitions(fluid_sim_vulkan PRIVATE FLUID_HAS_IMGUI=0)
endif()

if(MSVC)
    target_compile_options(fluid_sim_vulkan PRIVATE /W4 /permissive-)
else()
    target_compile_options(fluid_sim_vulkan PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---- Shaders ----
find_program(GLSLC glslc)
if(NOT GLSLC)
    message(FATAL_ERROR "glslc not found (part of Vulkan SDK) – required to build shaders.")
endif()

set(FLUID_SHADER_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/triangle.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/triangle.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/particles.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/particles.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/particle_update.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/count_sort.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/scan.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/hash_keys.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/reorder.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/reorder_vel.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/copyback_vel.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/density.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/pressure.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/external_forces.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/viscosity.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/integrate.comp
)

set(FLUID_SHADER_BINARIES "")
foreach(SHADER ${FLUID_SHADER_SOURCES})
    get_filename_component(SHADER_NAME ${SHADER} NAME)
    set(OUTPUT_SPV ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/${SHADER_NAME}.spv)
    add_custom_command(
        OUTPUT ${OUTPUT_SPV}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders
        COMMAND ${GLSLC} -o ${OUTPUT_SPV} ${SHADER}
        DEPENDS ${SHADER}
        COMMENT "Compiling ${SHADER_NAME} to SPIR-V"
        VERBATIM
    )
    list(APPEND FLUID_SHADER_BINARIES ${OUTPUT_SPV})
endforeach()

add_custom_target(fluid_shaders DEPENDS ${FLUID_SHADER_BINARIES})
add_dependencies(fluid_sim_vulkan fluid_shaders)
target_compile_definitions(fluid_sim_vulkan PRIVATE FLUID_SHADER_DIR="${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders")
