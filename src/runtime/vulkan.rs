//! `--target vulkan`: device buffers are Vulkan storage buffers in host-visible memory
//! and each `launch` runs a SPIR-V compute pipeline (compiled from the kernel's GLSL by
//! glslangValidator at build time) and waits for it. Works with any Vulkan 1.1 driver:
//! NVIDIA, AMD, Intel, Apple (MoltenVK), Android, and Mesa's software lavapipe.
//! `C2_VK_DEVICE=<n>` picks a device; otherwise the first discrete GPU, then any.
pub const GPU_VULKAN: &str = r#"
#include <vulkan/vulkan.h>
namespace c2rt {
inline void vk_check(VkResult r, const char* what) noexcept {
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "Vulkan error %d in %s\n", static_cast<int>(r), what);
        std::exit(103);
    }
}
struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};
    std::uint32_t max_block = 0;
};
inline VkCtx& vk() {
    static VkCtx c = [] {
        VkCtx c;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "c2";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        vk_check(vkCreateInstance(&ici, nullptr, &c.inst), "vkCreateInstance (is a Vulkan driver installed?)");
        VkPhysicalDevice pds[16];
        std::uint32_t n = 16;
        vkEnumeratePhysicalDevices(c.inst, &n, pds);
        if (n == 0) {
            std::fprintf(stderr, "error: no Vulkan device found\n");
            std::exit(103);
        }
        std::uint32_t pick = 0;
        for (std::uint32_t i = n; i-- > 0;) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(pds[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pick = i;
        }
        if (const char* e = std::getenv("C2_VK_DEVICE")) pick = static_cast<std::uint32_t>(std::atoi(e)) % n;
        c.pd = pds[pick];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(c.pd, &props);
        c.max_block = props.limits.maxComputeWorkGroupSize[0];
        vkGetPhysicalDeviceMemoryProperties(c.pd, &c.mem);
        VkQueueFamilyProperties qf[16];
        std::uint32_t nq = 16, family = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nq, qf);
        while (family < nq && !(qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        if (family == nq) {
            std::fprintf(stderr, "error: the Vulkan device has no compute queue\n");
            std::exit(103);
        }
        VkPhysicalDeviceFeatures have{}, want{};
        vkGetPhysicalDeviceFeatures(c.pd, &have);
        want.shaderInt64 = have.shaderInt64;
        want.shaderFloat64 = have.shaderFloat64;
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.pEnabledFeatures = &want;
        vk_check(vkCreateDevice(c.pd, &di, nullptr, &c.dev), "vkCreateDevice");
        vkGetDeviceQueue(c.dev, family, 0, &c.queue);
        VkCommandPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = family;
        vk_check(vkCreateCommandPool(c.dev, &pi, nullptr, &c.pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = c.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(c.dev, &ai, &c.cmd), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vk_check(vkCreateFence(c.dev, &fi, nullptr, &c.fence), "vkCreateFence");
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpi.maxSets = 16;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        vk_check(vkCreateDescriptorPool(c.dev, &dpi, nullptr, &c.dpool), "vkCreateDescriptorPool");
        return c;
    }();
    return c;
}
template <class T>
struct Device {
    T* d = nullptr;
    i64 n = 0;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    Device() = default;
    explicit Device(i64 count) noexcept : n(count) {
        VkCtx& c = vk();
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = static_cast<VkDeviceSize>(count > 0 ? count : 1) * sizeof(T);
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(c.dev, &bi, nullptr, &buf), "vkCreateBuffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(c.dev, buf, &req);
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        std::uint32_t type = ~0u;
        for (int pass = 0; pass < 2 && type == ~0u; ++pass) {
            const VkMemoryPropertyFlags need = pass == 0 ? (host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) : host;
            for (std::uint32_t i = 0; i < c.mem.memoryTypeCount; ++i)
                if ((req.memoryTypeBits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & need) == need && type == ~0u) type = i;
        }
        if (type == ~0u) {
            std::fprintf(stderr, "error: no host-visible Vulkan memory\n");
            std::exit(103);
        }
        VkMemoryAllocateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mi.allocationSize = req.size;
        mi.memoryTypeIndex = type;
        vk_check(vkAllocateMemory(c.dev, &mi, nullptr, &memory), "vkAllocateMemory (out of GPU memory?)");
        vk_check(vkBindBufferMemory(c.dev, buf, memory, 0), "vkBindBufferMemory");
        void* p = nullptr;
        vk_check(vkMapMemory(c.dev, memory, 0, VK_WHOLE_SIZE, 0, &p), "vkMapMemory");
        d = static_cast<T*>(p);
        std::memset(p, 0, static_cast<std::size_t>(bi.size));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& o) noexcept : d(o.d), n(o.n), buf(o.buf), memory(o.memory) { o.d = nullptr, o.n = 0, o.buf = VK_NULL_HANDLE, o.memory = VK_NULL_HANDLE; }
    Device& operator=(Device&& o) noexcept {
        if (this != &o) {
            release_all();
            d = o.d, n = o.n, buf = o.buf, memory = o.memory;
            o.d = nullptr, o.n = 0, o.buf = VK_NULL_HANDLE, o.memory = VK_NULL_HANDLE;
        }
        return *this;
    }
    ~Device() { release_all(); }
    void release_all() noexcept {
        if (!buf) return;
        VkCtx& c = vk();
        vkUnmapMemory(c.dev, memory);
        vkDestroyBuffer(c.dev, buf, nullptr);
        vkFreeMemory(c.dev, memory, nullptr);
        buf = VK_NULL_HANDLE;
    }
};
template <class T, class X>
inline void to_device(Device<T>& dev, const X& x, const char* file, int line) noexcept {
    auto v = view(x);
    if (numel(v) > dev.n) fail(file, line, "tensor is larger than the device buffer", numel(v), dev.n);
    constexpr int R = sizeof(v.n) / sizeof(i64);
    View<T, R> dst;
    dst.d = dev.d;
    i64 st = 1;
    for (int k = R - 1; k >= 0; --k) dst.n[k] = v.n[k], dst.s[k] = st, st *= v.n[k];
    copy(dst, v);
}
template <class X, class T>
inline void to_host(const X& x, const Device<T>& dev, const char* file, int line) noexcept {
    auto v = view(x);
    if (numel(v) > dev.n) fail(file, line, "tensor is larger than the device buffer", numel(v), dev.n);
    constexpr int R = sizeof(v.n) / sizeof(i64);
    View<T, R> src;
    src.d = dev.d;
    i64 st = 1;
    for (int k = R - 1; k >= 0; --k) src.n[k] = v.n[k], src.s[k] = st, st *= v.n[k];
    copy(v, src);
}
/// One kernel: its SPIR-V and, once used, its pipelines (one per block size).
struct VkKernel {
    const std::uint32_t* spv;
    std::size_t words;
    std::uint32_t buffers, push;
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    i64 blocks[8] = {};
    VkPipeline pipes[8] = {};
    int npipes = 0;
};
inline VkPipeline vk_pipeline(VkKernel& k, i64 block) {
    VkCtx& c = vk();
    if (!k.module) {
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = k.words * 4;
        si.pCode = k.spv;
        vk_check(vkCreateShaderModule(c.dev, &si, nullptr, &k.module), "vkCreateShaderModule");
        VkDescriptorSetLayoutBinding b[64];
        for (std::uint32_t i = 0; i < k.buffers; ++i) b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = k.buffers;
        li.pBindings = b;
        vk_check(vkCreateDescriptorSetLayout(c.dev, &li, nullptr, &k.layout), "vkCreateDescriptorSetLayout");
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push};
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &k.layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pr;
        vk_check(vkCreatePipelineLayout(c.dev, &pli, nullptr, &k.pipe_layout), "vkCreatePipelineLayout");
    }
    for (int i = 0; i < k.npipes; ++i)
        if (k.blocks[i] == block) return k.pipes[i];
    const std::uint32_t size = static_cast<std::uint32_t>(block);
    VkSpecializationMapEntry me{0, 0, 4};
    VkSpecializationInfo spec{1, &me, 4, &size};
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = k.module;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = &spec;
    ci.layout = k.pipe_layout;
    VkPipeline p;
    vk_check(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p), "vkCreateComputePipelines");
    const int slot = k.npipes < 8 ? k.npipes++ : 7;
    k.blocks[slot] = block, k.pipes[slot] = p;
    return p;
}
/// Runs kernel `k` on `grid` blocks of `block` threads and waits for it.
inline void vk_launch(VkKernel& k, i64 grid, i64 block, const VkBuffer* bufs, unsigned char* args, const char* file, int line) {
    VkCtx& c = vk();
    if (grid <= 0 || block <= 0) fail(file, line, "launch needs a positive grid and block size", grid, block);
    if (block > static_cast<i64>(c.max_block)) fail(file, line, "block size exceeds the device's limit", block, static_cast<i64>(c.max_block));
    std::memcpy(args + k.push - 8, &grid, 8);
    VkPipeline pipe = vk_pipeline(k, block);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (k.buffers > 0) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = c.dpool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &k.layout;
        vk_check(vkAllocateDescriptorSets(c.dev, &ai, &set), "vkAllocateDescriptorSets");
        VkDescriptorBufferInfo info[64];
        VkWriteDescriptorSet w[64];
        for (std::uint32_t i = 0; i < k.buffers; ++i) {
            info[i] = {bufs[i], 0, VK_WHOLE_SIZE};
            w[i] = {};
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = set;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(c.dev, k.buffers, w, 0, nullptr);
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(c.cmd, &bi), "vkBeginCommandBuffer");
    vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (set) vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(c.cmd, k.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push, args);
    const i64 gx = grid < 65535 ? grid : 65535;
    vkCmdDispatch(c.cmd, static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>((grid + gx - 1) / gx), 1);
    vk_check(vkEndCommandBuffer(c.cmd), "vkEndCommandBuffer");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c.cmd;
    vk_check(vkQueueSubmit(c.queue, 1, &si, c.fence), "vkQueueSubmit");
    vk_check(vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, ~0ull), "vkWaitForFences");
    vk_check(vkResetFences(c.dev, 1, &c.fence), "vkResetFences");
    vk_check(vkResetCommandBuffer(c.cmd, 0), "vkResetCommandBuffer");
    if (set) vkFreeDescriptorSets(c.dev, c.dpool, 1, &set);
}
}  // namespace c2rt
"#;

/// `--target hip`: the CUDA runtime layer with the CUDA API renamed to HIP's (the kernels
/// and `<<<grid, block>>>` launches are the same in both).
pub const HIP_HEADER: &str = r#"
#define C2_HIP 1
#include <hip/hip_runtime.h>
#define cudaError_t hipError_t
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemset hipMemset
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetErrorString hipGetErrorString
"#;
