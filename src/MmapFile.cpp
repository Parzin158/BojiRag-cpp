// ===========================================================================
// MmapFile.cpp — 只读整文件 mmap（POSIX）
// ===========================================================================
//
// 启动时把 vectors.bin / chunks.bin 等一次性映射；查询路径不再 read()。
// 制品必须不可变：运行中 truncate/覆盖映射文件会触发 SIGBUS。重新构建请
// 写新版本目录，再让 ragd reload。
#include "boji/MmapFile.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <utility>

namespace boji {

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

MappedFile MappedFile::OpenReadOnly(const std::string& path, std::string* error) {
    MappedFile mf;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (error) *error = "open 失败: " + path;
        return mf;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size == 0) {
        ::close(fd);
        if (error) *error = "文件为空或不可读: " + path;
        return mf;
    }
    // MAP_PRIVATE + PROT_READ：只读映射，写时不回写文件。
//
// 重要：MAP_PRIVATE 只保证“本进程不写回”，并不防止其他进程 truncate
// 同一个文件。文件被截断后访问超出新 EOF 的页会触发 SIGBUS。因此
// 制品目录在服务期间必须保持不可变（写新目录 + reload，而不是原地重建）。
    void* view = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        if (error) *error = "mmap 失败: " + path;
        return mf;
    }
    // 映射完成后即可关闭 fd。
    ::close(fd);
    mf.data_ = static_cast<char*>(view);
    mf.size_ = static_cast<std::size_t>(st.st_size);
    return mf;
}

// 解除映射。析构/移动赋值都会调用；close 可重复调用（data_ 置空）。
// 注意：munmap 不会 flush，因为映射是只读的。
void MappedFile::close() {
    if (data_) ::munmap(data_, size_);
    data_ = nullptr;
    size_ = 0;
}

}  // namespace boji
