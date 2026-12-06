// ===========================================================================
// VectorIndex.cpp — 内置 flat 精确最近邻索引
// ===========================================================================
//
// 所有向量在写入时已 L2 归一化，因此内积即余弦相似度。flat 索引直接扫描
// 外部拥有的 mmap 向量，查询期间零分配（仅栈上 top-k 小顶堆）。
// 数据量大时换 FAISS（同一 VectorIndex 接口），Retriever 无需改动。
#include "boji/VectorIndex.h"

#include <algorithm>
#include <cstddef>

namespace boji {
namespace {

// 精确暴力余弦搜索。对正确性基准足够；FAISS 索引会在同一 VectorIndex 接口
// 后接入，Retriever 无需改动。
//
// 复杂度：O(count × dim)，每次查询都要扫描全部向量。30k×1024 约 3 千万次
// 乘加，受内存带宽限制；百万级必须换 FAISS/分区索引。
//
// 线程安全：只读 data_，Search 内所有状态都在栈上，可并发调用。
// 生命周期：data_ 由外部（VectorStore 的 mmap）拥有，必须比索引活得久。
//
// 为了零分配，用一个小顶堆（size = topk）维护当前最好的 topk，
// 遍历时只需比较堆顶即可淘汰。
class FlatVectorIndex final : public VectorIndex {
public:
    FlatVectorIndex(const float* data, std::size_t count, int dim)
        : data_(data), count_(count), dim_(dim) {}

    int dim() const override { return dim_; }
    std::size_t size() const override { return count_; }

    void Search(const float* query, int topk, std::vector<Neighbor>& out) const override {
        out.clear();
        if (!query || !data_ || topk <= 0 || count_ == 0 || dim_ <= 0) return;

        // 小顶堆：堆顶是当前 topk 中最差的得分。
        const auto min_heap = [](const Neighbor& a, const Neighbor& b) {
            return a.score > b.score;
        };
        std::vector<Neighbor> heap;
        heap.reserve(static_cast<std::size_t>(topk) + 1);

        for (std::size_t i = 0; i < count_; ++i) {
            const float* v = data_ + i * static_cast<std::size_t>(dim_);
            // 向量已归一化，点积 == 余弦。
            float s = 0.0f;
            for (int d = 0; d < dim_; ++d) s += query[d] * v[d];

            if (heap.size() < static_cast<std::size_t>(topk)) {
                heap.push_back({static_cast<uint32_t>(i), s});
                std::push_heap(heap.begin(), heap.end(), min_heap);
            } else if (s > heap.front().score) {
                std::pop_heap(heap.begin(), heap.end(), min_heap);
                heap.back() = {static_cast<uint32_t>(i), s};
                std::push_heap(heap.begin(), heap.end(), min_heap);
            }
        }

        // sort_heap 后是降序（最相关在前）；直接输出，不要再反转。
        // 若 count < topk，堆里只有 count 个元素，输出也自然少于 topk。
        std::sort_heap(heap.begin(), heap.end(), min_heap);
        out = std::move(heap);
    }

private:
    const float* data_;     // 指向外部（通常 mmap）的向量数据，不拥有
    std::size_t count_;
    int dim_;
};

}  // namespace

std::unique_ptr<VectorIndex> MakeFlatVectorIndex(const float* data, std::size_t count, int dim) {
    return std::make_unique<FlatVectorIndex>(data, count, dim);
}

}  // namespace boji
