// Isaac Sim 5.1 (Kit 107) uses a 32-bit count derived from maxMemoryAllocationSize.
// On driver 595 the "unlimited" value UINT64_MAX overflows this calculation.
// Narrow only that sentinel for the single Vulkan instance of the Dojo client.
// This layer does not intercept memory allocation, rendering or simulation calls.
#include <vulkan/vk_layer.h>
#include <cstdio>
#include <cstring>

static PFN_vkGetInstanceProcAddr downstream;
static PFN_vkGetPhysicalDeviceProperties2 query;

static void VKAPI_CALL properties(VkPhysicalDevice gpu, VkPhysicalDeviceProperties2* info) {
    query(gpu, info);
    for (auto* item = static_cast<VkBaseOutStructure*>(info->pNext); item; item = item->pNext) {
        VkDeviceSize* limit = nullptr;
        switch (item->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES:
                limit = &reinterpret_cast<VkPhysicalDeviceMaintenance3Properties*>(item)->maxMemoryAllocationSize;
                break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES:
                limit = &reinterpret_cast<VkPhysicalDeviceVulkan11Properties*>(item)->maxMemoryAllocationSize;
                break;
            default:
                continue;
        }
        if (*limit == UINT64_MAX) {
            *limit = UINT32_MAX;
        }
    }
}

static VkResult VKAPI_CALL create(const VkInstanceCreateInfo* info,
                                  const VkAllocationCallbacks* alloc, VkInstance* instance) {
    auto* chain = (VkLayerInstanceCreateInfo*)info->pNext;
    while (chain && (chain->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
                     chain->function != VK_LAYER_LINK_INFO)) {
        chain = (VkLayerInstanceCreateInfo*)chain->pNext;
    }
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    downstream = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    auto createInstance = (PFN_vkCreateInstance)downstream(nullptr, "vkCreateInstance");
    if (!createInstance) return VK_ERROR_INITIALIZATION_FAILED;
    auto result = createInstance(info, alloc, instance);
    if (result == VK_SUCCESS) {
        query = (PFN_vkGetPhysicalDeviceProperties2)downstream(*instance, "vkGetPhysicalDeviceProperties2");
        if (!query)
            query = (PFN_vkGetPhysicalDeviceProperties2)downstream(*instance, "vkGetPhysicalDeviceProperties2KHR");
        std::fprintf(stderr, "[RoboDojo] Kit 107 Vulkan allocation limit compatibility enabled\n");
    }
    return result;
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* name) {
    if (!std::strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
    if (!std::strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)create;
    if (query && (!std::strcmp(name, "vkGetPhysicalDeviceProperties2") ||
                  !std::strcmp(name, "vkGetPhysicalDeviceProperties2KHR")))
        return (PFN_vkVoidFunction)properties;
    return downstream ? downstream(instance, name) : nullptr;
}
