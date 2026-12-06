// 制品发布与完整性校验（方案 A：版本目录 + CURRENT）。
//
// 目录布局：
//   <root>/CURRENT                 # JSON：kb_version / dir / checksums_sha256
//   <root>/artifacts/artifact-<kb>/
//       manifest.txt
//       checksums.txt              # 每行 "<sha256>  <size>  <file>"
//       vectors.bin / chunks.bin / chunks.idx / chunks.meta.txt / metadata.db
//
// 设计目标：
//   * 构建失败只影响临时目录，CURRENT 与旧版本保持不变；
//   * 发布时先 fsync 文件，再 rename，再原子更新 CURRENT；
//   * 保留最近 N 个旧版本，支持回滚；
//   * 运行期可只校验尺寸（快）或全量校验 checksums（慢）。
#pragma once

#include <string>

namespace boji {

// 从 <root>/CURRENT 解析当前制品目录；dir 返回绝对/相对 root 的最终路径。
bool ResolveCurrentArtifact(const std::string& root, std::string* dir,
                            std::string* kb_version, std::string* error = nullptr);

// 把 temp_dir（已写完 manifest/checksums/数据）发布为
// <root>/artifacts/artifact-<kb_version>，并更新 CURRENT。
// keep_old_versions：除当前版本外保留的旧版本数量（默认 10）。
bool PublishArtifact(const std::string& root, const std::string& temp_dir,
                     const std::string& kb_version, int keep_old_versions,
                     std::string* error = nullptr);

// 校验 checksums.txt 中列出的所有文件（sha256 + size）。
bool VerifyArtifactChecksums(const std::string& artifact_dir,
                             std::string* error = nullptr);

// 生成/写入 <artifact_dir>/checksums.txt（由 VectorStoreWriter::Finalize 调用）。
bool WriteChecksumsFile(const std::string& artifact_dir, std::string* error = nullptr);

// 读取 CURRENT JSON 中的 checksums_sha256（没有则返回空）。
std::string CurrentChecksumsSha256(const std::string& root);

}  // namespace boji
