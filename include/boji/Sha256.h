// SHA-256（用于 kb_version / 文件指纹）。实现为标准算法，无第三方依赖。
//
// HexDigest() 对内部状态拷贝后做填充，同一对象可多次调用并得到相同摘要，
// 调用后仍可继续 Update()。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace boji {

class Sha256 {
public:
    Sha256();

    // 追加数据；可多次调用。
    void Update(const void* data, std::size_t size);
    void Update(std::string_view s) { Update(s.data(), s.size()); }

    // 返回 64 个小写十六进制字符；可重复调用，调用后仍可继续 Update。
    std::string HexDigest();

private:
    void Transform(const std::uint8_t block[64]);

    std::uint32_t h_[8];
    std::uint64_t bits_ = 0;      // 已处理的比特数
    std::uint8_t buf_[64];
    std::size_t buf_len_ = 0;
};

std::string Sha256Hex(std::string_view data);

// 把文件内容追加到 h；失败返回 false。
bool Sha256UpdateFile(Sha256& h, const std::string& path);

// 计算文件摘要；失败返回空串（ok 置 false）。
std::string Sha256FileHex(const std::string& path, bool* ok = nullptr);

}  // namespace boji
