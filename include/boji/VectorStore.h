// 向量库存储：向量 + 文本块 + 元数据的磁盘制品，只读、可 mmap。
//
// 两个角色：
//   VectorStoreWriter —— 构建期一次性写入（非线程安全，必须单线程顺序调用）；
//   VectorStore       —— 运行期只读打开（线程安全，可被多个 worker 共享）。
//
// 写入顺序约定：Create → AddDocMeta（每个 doc 一次）→ AddChunk（chunk.id 必须
// 从 0 连续递增）→ Finalize。Finalize 才会写 manifest.txt，因此构建失败时
// 目录里可能残留旧 manifest + 被截断的新二进制文件，不能当作有效制品使用。
//
// 读取约定：Open 会校验 format_version/dim/num_chunks/num_vectors/chunks.idx
// 尺寸/docs/chunk_meta/chunks_fts；运行期不再加文件锁。
//
// 它是离线构建器与只读运行时之间的唯一接口。
//
// 制品目录布局（1023 版，format_version=3）：
//   manifest.txt     key=value 头信息（维度、模型、分块参数、数量等）
//   vectors.bin      num_chunks * dim 的 float32，行主序，已 L2 归一化
//   chunks.bin       所有块的 UTF-8 文本拼接
//   chunks.idx       定长记录：offset/len/doc_id/seq/page/page_end/flags（32 字节）
//   chunks.meta.txt  每行 "<chunk_id>\t<section_path>"
//   metadata.db      SQLite：docs 元数据表 + chunk_meta(key/value) + chunks_fts（FTS5）
//   vectors.faiss    可选：FAISS 索引（index_type=hnsw 或 flat）
//
// 不做父子分块：所有块都带向量，chunk id 连续 [0, num_chunks)。
#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "boji/MmapFile.h"
#include "boji/Types.h"
#include "boji/VectorIndex.h"

struct sqlite3;  // 前向声明，避免在头文件暴露 sqlite3.h

namespace boji {

struct Manifest {
    int format_version = 3;
    int dim = 0;                 // 向量维度
    std::string embedder;        // 嵌入器名称（如 "hash"、"bge-m3"）
    std::string chunker;         // 分块器名称
    std::string chunker_ver;     // 分块规则版本（含 token / overlap 参数）
    std::string fts_ver;         // FTS5 分词规则版本（bigram/unicode61）
    std::string model_sha;       // 模型文件指纹
    std::string tokenizer_sha;   // tokenizer 文件指纹
    std::string doc_set_hash;    // 文档集合指纹
    std::string kb_version;      // sha256(model, tokenizer, chunker, doc_set)
    std::string index_type;      // 索引类型："flat" | "hnsw"
    // 嵌入器运行期参数：保证查询侧与建库侧完全一致（e5 的前缀、池化方式等）。
    std::string embed_query_prefix;
    std::string embed_passage_prefix;
    std::string embed_pooling;   // "cls" | "mean"
    std::string embed_tokenizer; // SentencePiece 路径（空表示模型同目录）
    int embed_max_length = 512;
    std::size_t chunk_size = 0;  // 目标块大小（token）
    std::size_t overlap = 0;     // 重叠（token）
    uint64_t num_docs = 0;
    uint64_t num_chunks = 0;     // 块数
    uint64_t num_vectors = 0;    // == num_chunks（保留字段，兼容旧代码）
};

// 定长位置记录，保持 POD，以便原样落盘、mmap 加载。
//
// 注意：这里直接按本机字节序/对齐写盘（当前只支持 x86_64 小端 Linux）；
// 它不是跨平台可移植格式，format_version 变化时应整体重建。
struct ChunkLocation {
    uint64_t offset = 0;       // 在 chunks.bin 中的字节偏移
    uint32_t length = 0;       // 文本字节长度
    uint32_t doc_id = 0;       // 所属文档
    uint32_t seq = 0;          // 文档内顺序
    int32_t page = 0;          // 起始页（1-based；非 PDF 为 0）
    int32_t page_end = 0;      // 结束页
    uint32_t flags = 0;        // kFlagExercise / kFlagAnswer / kFlagExample
};
static_assert(sizeof(ChunkLocation) == 32, "ChunkLocation 必须保持 32 字节");

class VectorStoreWriter {
public:
    static std::unique_ptr<VectorStoreWriter> Create(const std::string& dir,
                                                     const Manifest& manifest,
                                                     std::string* error = nullptr);

    ~VectorStoreWriter();
    VectorStoreWriter(const VectorStoreWriter&) = delete;
    VectorStoreWriter& operator=(const VectorStoreWriter&) = delete;

    void AddDocMeta(const Metadata& meta);
    // 加入一个块（带向量）。块必须按连续编号顺序（0, 1, 2, ...）添加。
    void AddChunk(const Chunk& chunk, const float* vec);

    bool Finalize(std::string* error = nullptr);

private:
    VectorStoreWriter();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 只读视图。所有 getter 只读内存/mmap，不加锁；
// 需要 SQLite 的接口（BM25 / attributes / filters）内部使用连接池。
class VectorStore {
public:
    struct OpenOptions {
        int sqlite_pool_size = 0;  // 0 = 自动（clamp(hw, 2, 16)）
        int sqlite_mmap_mb = 0;    // 0 = 默认 256 MB
    };

    static std::unique_ptr<VectorStore> Open(const std::string& dir,
                                             std::string* error = nullptr);
    static std::unique_ptr<VectorStore> Open(const std::string& dir,
                                             const OpenOptions& options,
                                             std::string* error = nullptr);
    // 只读取/解析 manifest.txt（不打开 DB/索引/模型）。用于 reload 前比对
    // model_sha/tokenizer_sha，避免“先加载 1GB 模型再拒绝”。
    static bool ReadManifest(const std::string& dir, Manifest* out,
                             std::string* error = nullptr);
    ~VectorStore();
    VectorStore(const VectorStore&) = delete;
    VectorStore& operator=(const VectorStore&) = delete;

    const Manifest& manifest() const { return manifest_; }
    const VectorIndex& vectors() const { return *index_; }

    std::size_t chunk_count() const { return chunk_count_; }   // 块数
    std::size_t vector_count() const { return vector_count_; } // == chunk_count_
    std::string_view chunk_text(ChunkId id) const;
    DocId chunk_doc(ChunkId id) const;
    uint32_t chunk_seq(ChunkId id) const;
    int32_t chunk_page(ChunkId id) const;
    int32_t chunk_page_end(ChunkId id) const;
    uint32_t chunk_flags(ChunkId id) const;
    std::string_view chunk_section(ChunkId id) const;
    const Metadata& doc_meta(DocId id) const;

    using AttributeMap = std::map<std::string, std::string>;
    // 读取某个 chunk 的通用元数据（chunk_meta 表；不存在时返回空 map）。
    // 单条查询；检索路径应优先用 chunk_attributes_batch，避免 top_k 级 N+1。
    AttributeMap chunk_attributes(ChunkId id) const;
    // 批量读取 attributes；结果与 ids 一一对应。内部按 SQLite 变量上限分批，
    // 检索 top_k 只开一次连接即可（DESIGN_AUDIT B9）。
    std::vector<AttributeMap> chunk_attributes_batch(
        const std::vector<ChunkId>& ids, std::string* error = nullptr) const;
    // 返回满足全部 key=value 的 chunk id（升序）。任一 key/value 不存在则返回空。
    // 空 filters 返回空（调用方应先判断“是否有过滤”）。
    std::vector<ChunkId> FilterChunks(const AttributeMap& filters) const;

    // FTS5 BM25 检索：match_query 为「OR 连接的分词串」，返回按相关度降序的
    // (chunk_id, score)，score 为 -bm25（越大越相关），最多 limit 个。
    // 线程安全：内部使用只读连接池。
    void SearchBM25(const std::string& match_query, int limit,
                    std::vector<std::pair<uint32_t, float>>& out,
                    std::string* error = nullptr) const;

    // 带硬过滤的精确向量检索（暴力扫描 mmap 向量）。用于通用 metadata
    // 过滤：FAISS 的全局召回无法保证过滤后仍有足够候选。
    void SearchVectorsFiltered(const float* query, int topk,
                               const std::function<bool(ChunkId)>& keep,
                               std::vector<Neighbor>& out) const;

private:
    VectorStore() = default;

    // 从连接池取/还一个只读 SQLite 连接。
    sqlite3* AcquireDb() const;
    void ReleaseDb(sqlite3* db) const;

    Manifest manifest_;
    MappedFile vectors_file_;   // vectors.bin 的映射
    MappedFile chunks_file_;    // chunks.bin 的映射
    std::unique_ptr<VectorIndex> index_;
    std::vector<ChunkLocation> locations_;  // 按 chunk id 索引
    std::vector<std::string> sections_;     // 按 chunk id 索引的标题层级
    std::vector<Metadata> docs_;            // 按 doc id 索引

    // 只读 SQLite 连接池（metadata.db）。每个连接同一时刻只被一个线程使用。
    mutable std::mutex db_mutex_;
    mutable std::condition_variable db_cv_;
    mutable std::vector<sqlite3*> db_pool_;

    std::size_t chunk_count_ = 0;
    std::size_t vector_count_ = 0;
};

}  // namespace boji
