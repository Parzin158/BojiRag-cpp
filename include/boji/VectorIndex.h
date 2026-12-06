// 向量索引：对已存储向量做（近似/精确）最近邻搜索。
//
// 线程安全：Search 是 const 且只读 data_/索引；内置 flat 与 FAISS flat 可并发；
// FAISS HNSW 也按“只读并发 search”使用。实现内部不应保存查询级可变状态。
//
// 索引操作的是「别处拥有」的向量（通常是一块 MappedFile），这正是 VectorStore
// 能够保持只读、并在多线程/多进程间共享的关键。内置暴力 flat 索引；启用
// BOJI_WITH_FAISS 后同一接口还可使用 FAISS flat/HNSW，Retriever 无需改动。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace boji {

struct Neighbor {
    uint32_t id = 0;     // 向量编号（即 ChunkId）
    float score = 0.0f;  // 相似度得分
};

class VectorIndex {
public:
    virtual ~VectorIndex() = default;
    virtual int dim() const = 0;
    virtual std::size_t size() const = 0;

    // 返回至多 topk 个邻居，按得分降序。所有已存向量与 query 均已做
    // L2 归一化，因此 score 即余弦相似度。
    virtual void Search(const float* query, int topk,
                        std::vector<Neighbor>& out) const = 0;
};

// 创建 flat 索引。`data` 必须在索引生命周期内保持有效
// （行主序，count * dim 个 float）。不拥有 data。
std::unique_ptr<VectorIndex> MakeFlatVectorIndex(const float* data, std::size_t count, int dim);

// ---- FAISS（可选，BOJI_WITH_FAISS）----
// 从 FAISS 索引文件加载（实现于 FaissVectorIndex.cpp）。
std::unique_ptr<VectorIndex> MakeFaissVectorIndex(const std::string& path, std::string* error);
// 构建并保存 FAISS HNSW 索引（内积度量，向量需已 L2 归一化）。
bool BuildFaissHnswIndex(const float* data, std::size_t count, int dim,
                         int m, int ef_construction, const std::string& path,
                         std::string* error);

// 构建并保存 FAISS FlatIP 索引（IndexIDMap2(IndexFlatIP)，label == chunk_id）。
bool BuildFaissFlatIndex(const float* data, std::size_t count, int dim,
                         const std::string& path, std::string* error);

}  // namespace boji
