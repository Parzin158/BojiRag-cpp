// 对外入口：查询引擎 RagEngine（组合 Retriever + Generator）与离线构建器
// RagBuilder。
//
// RagEngine 是“打开后不可变”的只读对象：
//   * Open 时加载 VectorStore（mmap）、Embedder、Retriever、可选 Reranker；
//   * 之后 Query/EmbedBatch 可被任意多线程并发调用；
//   * 底层 mmap 的 string_view 生命周期与 RagEngine 相同。
//
// RagBuilder 是单线程、一次性构建器：
//   * AddFile/AddChunks 只是把文档/预分块放入内存队列；
//   * Build 才真正分块、向量化、写制品；
//   * 构建期间所有 chunk 文本与向量都在内存中，语料很大时会占用大量 RSS。
#pragma once

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "boji/Embedder.h"
#include "boji/Generator.h"
#include "boji/Reranker.h"
#include "boji/Retriever.h"
#include "boji/TextChunker.h"
#include "boji/Types.h"
#include "boji/VectorStore.h"

namespace boji {

struct RagConfig {
    EmbedConfig embed;
    ChunkConfig chunk;
    // 分块策略："recursive"（递归字符分块）；1022 版不做父子分块。
    std::string chunker = "recursive";
    // 向量索引："flat"（内置暴力）或 "hnsw"（FAISS HNSW，需 BOJI_WITH_FAISS）。
    std::string index = "flat";
    int hnsw_m = 32;                 // HNSW 连接数
    int hnsw_ef_construction = 200;  // 构建期搜索宽度
};

// 运行期（查询侧）配置。
struct RagEngineConfig {
    // 覆盖制品清单中的嵌入模型（可选；为空则用 manifest.embedder）。
    // 用于「换模型文件不重建索引」（维度需与制品一致）。
    std::string embed_model;
    std::string embed_tokenizer;
    int embed_max_length = 0;        // 0 表示用制品清单中的值
    int embed_intra_op_threads = 0;
    int embed_inter_op_threads = 0;
    int embed_batch_size = 0;        // 0 表示默认 32
    // 只读 SQLite 连接池 / mmap 大小；0 表示自动/默认。
    int store_sqlite_pool_size = 0;
    int store_sqlite_mmap_mb = 0;
    // 覆盖嵌入器前缀/池化（为空则用制品清单中的值）。
    std::string embed_query_prefix;
    std::string embed_passage_prefix;
    std::string embed_pooling;
    // 非空时校验制品 manifest 的 kb_version；不一致则 Open 失败。
    std::string expected_kb_version;
    // 重排器（可选）：空或 "none" 表示不加载；否则形如 "onnx:<模型路径>"。
    std::string reranker;
    std::string reranker_tokenizer;
    int rerank_max_length = 512;
    int rerank_batch = 32;
};

struct QueryResult {
    std::vector<Hit> hits;
    GeneratedText text;
    QueryStats stats;
};

// 只读、线程安全的查询引擎。
//
// Open() 会加载 VectorStore（mmap + 只读 SQLite）、构建 Embedder 与 Retriever
// （BM25 走 SQLite FTS5，不在内存建倒排），以及可选的重排器；之后便不可变，
// 可被任意数量的线程共享，读路径无锁。
class RagEngine {
public:
    static std::unique_ptr<RagEngine> Open(const std::string& dir,
                                           std::string* error = nullptr);
    // 带运行期配置（如重排器）的 Open。
    static std::unique_ptr<RagEngine> Open(const std::string& dir, const RagEngineConfig& cfg,
                                           std::string* error);
    ~RagEngine();
    RagEngine(const RagEngine&) = delete;
    RagEngine& operator=(const RagEngine&) = delete;

    QueryResult Query(std::string_view query, const QueryOptions& opts) const;

    // 批量嵌入（供 embed_batch 服务复用）；输出行主序、已 L2 归一化。
    void EmbedBatch(const std::vector<std::string_view>& texts, std::vector<float>& out) const;

    const Manifest& manifest() const;
    // 实际加载的嵌入器名称（可能被 RagEngineConfig 覆盖）。
    std::string_view embedder_name() const;
    // 供调用方直接使用底层组件（如自定义组装 context）。
    const VectorStore& store() const;
    const Retriever& retriever() const;

private:
    RagEngine();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct BuildStats {
    std::size_t docs = 0;
    std::size_t chunks = 0;
    double seconds = 0.0;
    std::string kb_version;  // 本次构建的制品版本（发布目录名/缓存 key）
};

// 离线、单线程的构建器：解析 -> 分块 -> 向量化 -> 写入 VectorStore。
class RagBuilder {
public:
    explicit RagBuilder(RagConfig cfg = {});
    ~RagBuilder();
    RagBuilder(const RagBuilder&) = delete;
    RagBuilder& operator=(const RagBuilder&) = delete;

    // 解析一个文件，并把得到的文档加入队列。
    bool AddFile(const std::string& path, std::string* error = nullptr);
    // 解析文件，并合并调用方提供的通用 metadata（同名 key 覆盖默认值）。
    bool AddFile(const std::string& path,
                 const std::map<std::string, std::string>& metadata,
                 std::string* error = nullptr);
    // 加入一份已解析的文档（供测试与其它解析器使用）。
    void AddDocument(Document doc);
    // 加入一份「已分块」文档：跳过分块，直接进入向量化等后续处理。
    // 文档级 attributes 下发到每个 chunk；PreChunk::attributes 覆盖同名 key。
    void AddChunks(PreChunkedDocument doc);

    // 设置本次构建的默认 metadata（对未显式提供的 key 生效）。
    void SetDefaultAttributes(std::map<std::string, std::string> attributes);

    // 分块、嵌入，并把制品写入 out_dir。
    BuildStats Build(const std::string& out_dir, std::string* error = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace boji
