// 只读整文件内存映射（仅 POSIX / Linux）。
//
// 重要：mmap 不复制文件内容。如果在映射期间文件被 truncate/覆盖，
// 访问相应页会触发 SIGBUS（即使 MAP_PRIVATE）。因此制品目录必须视为
// 不可变：不要在服务运行期间对同一目录重建，应写新目录后 reload。
// 另外，空文件会被当作打开失败（本项目的向量/文本文件都不应为空）。
//
// 运行时制品在构建完成后是静态的，因此我们直接 mmap 它们，让操作系统的
// 页缓存负责真正的缓存工作。这样多个线程（甚至多个进程）可以共享同一份
// 物理内存，而不会为每个使用者重复加载。
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace boji {

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    // 可移动、不可拷贝。
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    // 以只读方式映射一个已存在的文件。失败时返回无效对象，
    // 并在传入 error 时写入失败原因。
    static MappedFile OpenReadOnly(const std::string& path, std::string* error = nullptr);

    bool valid() const { return data_ != nullptr; }
    const char* data() const { return data_; }
    std::size_t size() const { return size_; }
    std::string_view view() const { return {data_, size_}; }

private:
    void close();

    char* data_ = nullptr; // 映射后的地址
    std::size_t size_ = 0;
};

}  // namespace boji
