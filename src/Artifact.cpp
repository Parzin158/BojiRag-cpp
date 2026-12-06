// ===========================================================================
// Artifact.cpp — 制品发布、CURRENT 指针与完整性校验
// ===========================================================================
//
// 发布是“先写临时目录，再原子切换”的两阶段流程：
//   1) 构建器把 manifest/checksums/数据写入临时目录；
//   2) PublishArtifact 对整棵树 fsync，rename 到 artifacts/artifact-<kb>；
//   3) 最后原子更新 CURRENT（写 CURRENT.tmp → fsync → rename）。
//
// 关键不变量：
//   * CURRENT 永远指向一个完整版本；构建/发布失败不会影响旧版本；
//   * 同 kb_version 重复发布是幂等的；
//   * 运行期只读，不需要构建锁；构建锁只保护同一 root 的并发发布。
#include "boji/Artifact.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "boji/Sha256.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace boji {
namespace fs = std::filesystem;
using json = nlohmann::json;
namespace {

const char* kCurrentName = "CURRENT";
const char* kChecksumsName = "checksums.txt";

std::string ReadFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool FsyncFile(const fs::path& p) {
#if defined(_WIN32)
    (void)p;
    return true;
#else
    const int fd = ::open(p.string().c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

bool FsyncDir(const fs::path& p) {
#if defined(_WIN32)
    (void)p;
    return true;
#else
    const int fd = ::open(p.string().c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

bool FsyncTree(const fs::path& root, std::string* error) {
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        if (!FsyncFile(entry.path())) {
            if (error) *error = "fsync 失败: " + entry.path().string();
            return false;
        }
    }
    if (ec) {
        if (error) *error = "遍历目录失败: " + ec.message();
        return false;
    }
    if (!FsyncDir(root)) {
        if (error) *error = "fsync 目录失败: " + root.string();
        return false;
    }
    return true;
}

// 构建锁：同一 root 同时只允许一个发布者。Windows 本地测试退化为无锁。
class BuildLock {
public:
    explicit BuildLock(const fs::path& root) {
#if !defined(_WIN32)
        fd_ = ::open((root / ".build.lock").string().c_str(), O_CREAT | O_RDWR, 0644);
        if (fd_ >= 0) ::flock(fd_, LOCK_EX);
#endif
    }
    ~BuildLock() {
#if !defined(_WIN32)
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
#endif
    }

private:
    int fd_ = -1;
};

std::vector<std::string> RequiredArtifactFiles(bool has_faiss) {
    std::vector<std::string> files = {
        "manifest.txt", "vectors.bin", "chunks.bin",
        "chunks.idx", "chunks.meta.txt", "metadata.db"};
    if (has_faiss) files.push_back("vectors.faiss");
    return files;
}

bool WriteCurrent(const fs::path& root, const std::string& kb_version,
                  const std::string& dir, const std::string& checksums_sha,
                  std::string* error) {
    json j{{"kb_version", kb_version}, {"dir", dir},
           {"checksums_sha256", checksums_sha}};
    const fs::path tmp = root / (std::string(kCurrentName) + ".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << j.dump(2) << "\n";
        if (!f.good()) {
            if (error) *error = "写 CURRENT.tmp 失败";
            return false;
        }
    }
    if (!FsyncFile(tmp)) {
        if (error) *error = "fsync CURRENT.tmp 失败";
        return false;
    }
    std::error_code ec;
#if defined(_WIN32)
    fs::remove(root / kCurrentName, ec);
#endif
    fs::rename(tmp, root / kCurrentName, ec);
    if (ec) {
        if (error) *error = "更新 CURRENT 失败: " + ec.message();
        return false;
    }
    FsyncDir(root);
    return true;
}

void CleanupOldVersions(const fs::path& root, const std::string& current_dir,
                        int keep_old_versions) {
    if (keep_old_versions < 0) return;
    const fs::path artifacts = root / "artifacts";
    std::error_code ec;
    std::vector<fs::directory_entry> dirs;
    for (const auto& e : fs::directory_iterator(artifacts, ec)) {
        if (ec) return;
        if (!e.is_directory()) continue;
        const std::string name = e.path().filename().string();
        if (name.rfind("artifact-", 0) != 0) continue;
        dirs.push_back(e);
    }
    std::sort(dirs.begin(), dirs.end(), [](const auto& a, const auto& b) {
        std::error_code e1, e2;
        return fs::last_write_time(a.path(), e1) > fs::last_write_time(b.path(), e2);
    });
    const fs::path current = fs::weakly_canonical(current_dir, ec);
    int kept_old = 0;
    for (const auto& d : dirs) {
        std::error_code cec;
        if (fs::weakly_canonical(d.path(), cec) == current) continue;
        if (kept_old < keep_old_versions) {
            ++kept_old;
            continue;
        }
        fs::remove_all(d.path(), cec);
    }
}

}  // namespace

bool WriteChecksumsFile(const std::string& artifact_dir, std::string* error) {
    const fs::path dir(artifact_dir);
    std::error_code ec;
    // 列表固定为制品必需文件；FAISS 索引存在时额外计入。
    // 尺寸 + SHA-256 一起记录，运行期可先比尺寸（快）再决定是否全量校验。
    const bool has_faiss = fs::exists(dir / "vectors.faiss", ec);
    std::string out;
    for (const std::string& name : RequiredArtifactFiles(has_faiss)) {
        const fs::path p = dir / name;
        bool ok = false;
        const std::string sha = Sha256FileHex(p.string(), &ok);
        if (!ok) {
            if (error) *error = "计算校验和失败: " + p.string();
            return false;
        }
        out += sha;
        out += "  ";
        out += std::to_string(fs::file_size(p, ec));
        out += "  ";
        out += name;
        out += "\n";
    }
    std::ofstream f(dir / kChecksumsName, std::ios::binary | std::ios::trunc);
    f << out;
    if (!f.good()) {
        if (error) *error = "写 checksums.txt 失败";
        return false;
    }
    return true;
}

bool VerifyArtifactChecksums(const std::string& artifact_dir, std::string* error) {
    const fs::path dir(artifact_dir);
    std::ifstream f(dir / kChecksumsName, std::ios::binary);
    if (!f) {
        if (error) *error = "缺少 checksums.txt: " + artifact_dir;
        return false;
    }
    // 逐行校验 “sha256  size  name”。name 只允许当前目录下的单文件名，
    // 防止损坏/恶意 checksums.txt 通过 ../ 读取制品目录外的文件。
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string sha, name;
        unsigned long long size = 0;
        if (!(ss >> sha >> size >> name)) {
            if (error) *error = "checksums.txt 行格式错误: " + line;
            return false;
        }
        if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
            name == ".." || name == ".") {
            if (error) *error = "checksums.txt 文件名非法: " + name;
            return false;
        }
        const fs::path p = dir / name;
        std::error_code ec;
        const auto actual_size = fs::file_size(p, ec);
        if (ec || static_cast<unsigned long long>(actual_size) != size) {
            if (error) *error = "文件尺寸不匹配: " + name;
            return false;
        }
        bool ok = false;
        const std::string actual = Sha256FileHex(p.string(), &ok);
        if (!ok || actual != sha) {
            if (error) *error = "文件校验和不匹配: " + name;
            return false;
        }
    }
    return true;
}

bool PublishArtifact(const std::string& root, const std::string& temp_dir,
                     const std::string& kb_version, int keep_old_versions,
                     std::string* error) {
    const fs::path root_path(root);
    std::error_code ec;
    fs::create_directories(root_path / "artifacts", ec);
    if (ec) {
        if (error) *error = "创建 artifacts 目录失败: " + ec.message();
        return false;
    }
    // 同一 root 同时只允许一个发布者，避免两个构建同时改 CURRENT。
    BuildLock lock(root_path);

    const fs::path temp(temp_dir);
    if (!fs::exists(temp / kChecksumsName, ec)) {
        if (error) *error = "临时目录缺少 checksums.txt";
        return false;
    }
    // 先把临时目录里的所有文件和目录项刷盘，再做 rename：
    // 这样断电后不会出现“CURRENT 已指向新版本，但数据页还没落盘”。
    if (!FsyncTree(temp, error)) return false;

    const fs::path final_dir = root_path / "artifacts" / ("artifact-" + kb_version);
    if (fs::exists(final_dir, ec)) {
        // 幂等：同版本已存在则丢弃临时目录；不同版本目录名冲突则报错。
        const std::string manifest = ReadFile(final_dir / "manifest.txt");
        if (manifest.find("kb_version=" + kb_version) == std::string::npos) {
            if (error) *error = "目标版本目录已存在但 kb_version 不一致";
            return false;
        }
        fs::remove_all(temp, ec);
    } else {
        // 同一文件系统内 rename 是原子的；跨文件系统会失败，因此构建临时目录
        // 应与 artifactRoot 放在同一挂载点。
        fs::rename(temp, final_dir, ec);
        if (ec) {
            if (error) *error = "rename 临时目录失败: " + ec.message();
            return false;
        }
        FsyncDir(root_path / "artifacts");
    }

    bool ok = false;
    const std::string checksums_sha = Sha256FileHex((final_dir / kChecksumsName).string(), &ok);
    if (!ok) {
        if (error) *error = "计算 checksums.txt 指纹失败";
        return false;
    }
    const std::string rel = "artifacts/artifact-" + kb_version;
    // 最后一步才是切换 CURRENT；此前任何失败都不会影响正在服务的旧版本。
    if (!WriteCurrent(root_path, kb_version, rel, checksums_sha, error)) return false;
    CleanupOldVersions(root_path, final_dir.string(), keep_old_versions);
    return true;
}

bool ResolveCurrentArtifact(const std::string& root, std::string* dir,
                            std::string* kb_version, std::string* error) {
    const fs::path root_path(root);
    const fs::path current = root_path / kCurrentName;
    const std::string text = ReadFile(current);
    if (text.empty()) {
        if (error) *error = "CURRENT 不存在或为空: " + current.string();
        return false;
    }
    try {
        const json j = json::parse(text);
        const std::string rel = j.at("dir").get<std::string>();
        const std::string kb = j.at("kb_version").get<std::string>();
        if (rel.find("..") != std::string::npos) {
            if (error) *error = "CURRENT.dir 非法";
            return false;
        }
        fs::path p = fs::path(rel);
        if (p.is_relative()) p = root_path / p;
        std::error_code ec;
        if (!fs::exists(p / "manifest.txt", ec)) {
            if (error) *error = "CURRENT 指向的制品不存在: " + p.string();
            return false;
        }
        if (dir) *dir = p.string();
        if (kb_version) *kb_version = kb;
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("CURRENT JSON 解析失败: ") + e.what();
        return false;
    }
}

std::string CurrentChecksumsSha256(const std::string& root) {
    const std::string text = ReadFile(fs::path(root) / kCurrentName);
    if (text.empty()) return {};
    try {
        return json::parse(text).value("checksums_sha256", std::string());
    } catch (...) {
        return {};
    }
}

}  // namespace boji
