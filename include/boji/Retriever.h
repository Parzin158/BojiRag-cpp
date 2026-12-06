// 检索器：把查询向量化后做多路召回（向量 + BM25），去冗余、融合、排序。
//
// Retrieve 的处理顺序（与“先召回再过滤”相反，过滤器在召回阶段生效）：
//   1) 若有 filters：先查 chunk_meta 得到允许的 chunk 集合；
//      若集合为空，直接返回空（缺失 key 视为不匹配）。
//   2) 向量召回：无过滤时走索引 top-N；有过滤时走精确全量扫描（SearchVectorsFiltered）。
//   3) BM25 召回：有过滤时先取全量命中，再按允许集合过滤。
//   4) RRF 融合：score = Σ 1/(rrf_k + rank)，两路等权。
//   5) 去冗余：token Jaccard ≥ 0.85 的近似重复块只保留第一个。
//   6) 取 top_k，并按 chunk 读取 attributes/page/section/flags。
//
// 复杂度：向量 flat O(N*dim)，BM25 由 FTS5 决定；去冗余 O(K^2 * 文本长度)。
// 线程安全：const 方法，不修改内部状态；依赖 VectorStore/Embedder 的只读并发安全。
#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "boji/Embedder.h"
#include "boji/Types.h"
#include "boji/VectorStore.h"

namespace boji {

class Retriever {
public:
    // 只保存 VectorStore / Embedder 的指针，不复制数据，也不在内存建倒排：
    // BM25 查询直接走 VectorStore 打开的只读 SQLite FTS5。
    // store 与 embedder 的生命周期必须长于本对象。
    Retriever(const VectorStore& store, const Embedder& embedder);
    ~Retriever();

    Retriever(const Retriever&) = delete;
    Retriever& operator=(const Retriever&) = delete;

    // 多路召回 + RRF 融合 + 去冗余，返回按得分降序的 top_k 结果。
    // stats 非空时填充阈值/超时统计（用于“无答案”判断与校准）。
    std::vector<Hit> Retrieve(std::string_view query, const QueryOptions& opts,
                              QueryStats* stats = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace boji
