// FAISS 向量索引（可选，BOJI_WITH_FAISS）。
//
// 索引在构建期用 BuildFaissHnswIndex() 离线构建并保存为 vectors.faiss，
// 运行期用 MakeFaissVectorIndex() 只读加载，替换内置的暴力 flat 索引。
// 使用「内积」度量（向量已 L2 归一化 → 内积 == 余弦）。
//
// 运行期注意：
//   * read_index 默认把整个索引读入堆内存；1M×1024 flat 约 4GB；
//     若需要 mmap 加载，可改用 faiss::read_index(path, IO_FLAG_MMAP)；
//   * HNSW 的 efSearch 没有写入索引/配置，使用 FAISS 默认值（通常 16），
//     高召回场景需要在加载后设置 index->hnsw.efSearch；
//   * 构建 HNSW 时没有用 IndexIDMap，label 依赖 add 顺序 == chunk_id；
//   * FAISS/OpenMP 的线程数不受本项目的 --workers 控制，可能线程超卖。
#include "boji/VectorIndex.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(BOJI_WITH_FAISS)
#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIDMap.h>
#include <faiss/index_io.h>
#endif

namespace boji {

#if defined(BOJI_WITH_FAISS)
namespace {

// 包装 faiss::Index，实现 VectorIndex 接口。
// FAISS CPU 索引对「不修改索引的并发 search」是线程安全的，因此这里不再加锁。
class FaissVectorIndex final : public VectorIndex {
public:
    // 接管 index 的所有权；析构时 delete。Search 是 const，但 FAISS 的
    // const search 内部可能有统计/缓存写操作，因此只保证“并发只读 search”
    // 这一用法（不与其他修改索引的操作并发）。
    ~FaissVectorIndex() override { delete index_; }

    int dim() const override { return index_ ? index_->d : 0; }
    std::size_t size() const override {
        return index_ ? static_cast<std::size_t>(index_->ntotal) : 0;
    }

    void Search(const float* query, int topk, std::vector<Neighbor>& out) const override {
        out.clear();
        if (!query || topk <= 0 || !index_) return;

        std::vector<float> distances(static_cast<std::size_t>(topk));
        std::vector<faiss::idx_t> labels(static_cast<std::size_t>(topk));
        index_->search(1, query, topk, distances.data(), labels.data());

        out.reserve(static_cast<std::size_t>(topk));
        for (int i = 0; i < topk; ++i) {
            if (labels[i] < 0) break;  // 结果不足 topk 时以 -1 填充
            // IndexFlatIP / HNSW(IP) 返回的 distance 就是内积（越大越相关），
            // 结果已按相似度降序排列；向量已 L2 归一化，因此就是余弦相似度。
            out.push_back({static_cast<uint32_t>(labels[i]), distances[i]});
        }
    }

private:
    faiss::Index* index_;
};

}  // namespace

std::unique_ptr<VectorIndex> MakeFaissVectorIndex(const std::string& path, std::string* error) {
    try {
        faiss::Index* index = faiss::read_index(path.c_str(), 0);
        if (!index) {
            if (error) *error = "加载 FAISS 索引失败: " + path;
            return nullptr;
        }
        return std::make_unique<FaissVectorIndex>(index);
    } catch (const std::exception& e) {
        if (error) *error = std::string("加载 FAISS 索引失败: ") + e.what();
        return nullptr;
    }
}

bool BuildFaissHnswIndex(const float* data, std::size_t count, int dim,
                         int m, int ef_construction, const std::string& path,
                         std::string* error) {
    try {
        faiss::IndexHNSWFlat index(dim, m, faiss::METRIC_INNER_PRODUCT);
        index.hnsw.efConstruction = ef_construction;
        index.add(static_cast<faiss::idx_t>(count), data);
        faiss::write_index(&index, path.c_str());
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("构建 FAISS 索引失败: ") + e.what();
        return false;
    }
}

bool BuildFaissFlatIndex(const float* data, std::size_t count, int dim,
                         const std::string& path, std::string* error) {
    try {
        faiss::IndexFlatIP flat(dim);
        faiss::IndexIDMap2 map(&flat);
        std::vector<faiss::idx_t> ids(count);
        for (std::size_t i = 0; i < count; ++i) {
            ids[i] = static_cast<faiss::idx_t>(i);
        }
        map.add_with_ids(static_cast<faiss::idx_t>(count), data, ids.data());
        faiss::write_index(&map, path.c_str());
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("构建 FAISS Flat 索引失败: ") + e.what();
        return false;
    }
}

#else  // BOJI_WITH_FAISS

std::unique_ptr<VectorIndex> MakeFaissVectorIndex(const std::string& path, std::string* error) {
    (void)path;
    if (error) *error = "未启用 FAISS（编译时需开启 BOJI_WITH_FAISS）";
    return nullptr;
}

bool BuildFaissHnswIndex(const float* data, std::size_t count, int dim,
                         int m, int ef_construction, const std::string& path,
                         std::string* error) {
    (void)data; (void)count; (void)dim; (void)m; (void)ef_construction; (void)path;
    if (error) *error = "未启用 FAISS（编译时需开启 BOJI_WITH_FAISS）";
    return false;
}

bool BuildFaissFlatIndex(const float* data, std::size_t count, int dim,
                         const std::string& path, std::string* error) {
    (void)data; (void)count; (void)dim; (void)path;
    if (error) *error = "未启用 FAISS（编译时需开启 BOJI_WITH_FAISS）";
    return false;
}

#endif  // BOJI_WITH_FAISS

}  // namespace boji
