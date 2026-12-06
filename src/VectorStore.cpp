// ===========================================================================
// VectorStore.cpp — 制品写入端 + mmap 只读读取端
// ===========================================================================
//
// 同一个文件里有两套生命周期：VectorStoreWriter（构建期，单线程写）与
// VectorStore（运行期，多线程只读）。阅读顺序与磁盘布局见下方
// “VectorStore 实现”注释块。
#include "boji/VectorStore.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <sqlite3.h>

#include <algorithm>
#include <iterator>
#include <thread>

#include "boji/Artifact.h"
#include "boji/Tokenize.h"

// ===========================================================================
// VectorStore 实现
// ===========================================================================
//
// 本文件同时包含“写”和“读”两端，阅读时先分清两套生命周期：
//
// 【写端 VectorStoreWriter】
//   Create(dir, manifest)
//     ├─ 删除旧 metadata.db / vectors.faiss（防止旧数据被误用）
//     ├─ 以 trunc 打开 chunks.bin / chunks.idx / vectors.bin
//     └─ 新建 metadata.db：docs + chunk_meta + chunks_fts，并 BEGIN 一个大事务
//   AddDocMeta(meta)  × 文档数
//   AddChunk(chunk, vec) × chunk 数（chunk.id 必须 0,1,2,... 连续）
//   Finalize()
//     ├─ flush/close 三个二进制文件
//     ├─ 写 chunks.meta.txt（chunk_id -> section_path）
//     ├─ COMMIT metadata.db
//     └─ 最后写 manifest.txt（它是“制品完整”的提交点）
//
// 【读端 VectorStore】
//   Open(dir)
//     ├─ 解析 manifest，校验 format_version/dim/num_chunks==num_vectors
//     ├─ mmap vectors.bin，加载 FAISS（可选）或建立 flat 索引
//     ├─ mmap chunks.bin，读取 chunks.idx 到内存
//     ├─ 读取 chunks.meta.txt 到 sections_
//     ├─ 打开只读 SQLite 连接池 + 读取 docs 表
//     └─ 校验 chunk_meta/chunks_fts 表存在
//   之后所有 getter 只读；需要 SQL 的接口从连接池借连接（NOMUTEX）。
//
// 失败语义：写端抛异常或返回 false 时，目录可能残留“旧 manifest + 新半成品”，
// 必须重新完整构建；不要对正在服务的目录执行构建（mmap 会被 truncate → SIGBUS）。

namespace boji {
namespace fs = std::filesystem;
namespace {

// 制品目录内的固定文件名。
const char* kManifestName = "manifest.txt";
const char* kVectorsName = "vectors.bin";
const char* kChunksName = "chunks.bin";
const char* kIndexName = "chunks.idx";
const char* kChunkMetaName = "chunks.meta.txt";
const char* kDbName = "metadata.db";  // SQLite（docs + chunk_meta + chunks_fts）
const char* kFaissName = "vectors.faiss";  // FAISS 索引（index_type=hnsw 时）

// 打开 SQLite 数据库（只读 + NOMUTEX + mmap）。NOMUTEX 表示连接不加锁，
// 由外部连接池保证同一时刻只有一个线程使用它。
sqlite3* OpenReadOnlyDb(const fs::path& path, std::string* error, int mmap_mb = 256) {
    sqlite3* db = nullptr;
    const std::string uri = "file:" + path.string() + "?mode=ro&immutable=1";
    const int rc = sqlite3_open_v2(uri.c_str(), &db,
                                   SQLITE_OPEN_READONLY | SQLITE_OPEN_URI | SQLITE_OPEN_NOMUTEX,
                                   nullptr);
    if (rc != SQLITE_OK) {
        if (db) sqlite3_close(db);
        if (error) *error = std::string("打开 SQLite 失败: ") + sqlite3_errstr(rc);
        return nullptr;
    }
    const std::string mmap_pragma =
        "PRAGMA mmap_size=" + std::to_string(mmap_mb * 1024 * 1024) + ";";
    sqlite3_exec(db, mmap_pragma.c_str(), nullptr, nullptr, nullptr);
    sqlite3_exec(db, "PRAGMA query_only=1;", nullptr, nullptr, nullptr);
    return db;
}

// 执行一条无结果 SQL，失败抛异常。
// 用途：建表、PRAGMA、BEGIN/COMMIT；不用于带参数的 DML。
void ExecSql(sqlite3* db, const char* sql) {
    char* err = nullptr;
    if (sqlite3_exec(db, sql, nullptr, nullptr, &err) != SQLITE_OK) {
        std::string msg = err ? err : "unknown";
        sqlite3_free(err);
        throw std::runtime_error(std::string("SQLite 执行失败: ") + msg);
    }
}

// 把可能破坏行结构的字符替换成空格（title/path 理论上不含，防御性处理）。
// 仅用于 manifest / chunks.meta.txt 这种“一行一条记录”的文本格式；
// SQLite 中的字段不需要（也不能）用这个函数处理。
std::string Sanitize(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    }
    return out;
}

bool ReadWholeFile(const std::string& path, std::string& out, std::string* error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (error) *error = "无法打开 " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

// 按制表符拆分一行。
// 注意：只在 chunks.meta.txt 的 "<id>\t<section>" 格式上使用；
// section 中的制表符在写入时已被 Sanitize 替换成空格。
std::vector<std::string> SplitTabs(std::string_view line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const std::size_t t = line.find('\t', start);
        if (t == std::string_view::npos) {
            fields.emplace_back(line.substr(start));
            break;
        }
        fields.emplace_back(line.substr(start, t - start));
        start = t + 1;
    }
    return fields;
}

// 解析 manifest.txt（key=value 行）。Open 与 ReadManifest 共用。
// 未知 key 忽略；畸形数值忽略，由调用方再做 dim/版本校验。
bool ParseManifestText(const std::string& text, Manifest* out) {
    std::istringstream ms(text);
    std::string line;
    while (std::getline(ms, line)) {
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);
        try {
            if (key == "format_version") out->format_version = std::stoi(val);
            else if (key == "dim") out->dim = std::stoi(val);
            else if (key == "embedder") out->embedder = val;
            else if (key == "chunker") out->chunker = val;
            else if (key == "chunker_ver") out->chunker_ver = val;
            else if (key == "fts_ver") out->fts_ver = val;
            else if (key == "model_sha") out->model_sha = val;
            else if (key == "tokenizer_sha") out->tokenizer_sha = val;
            else if (key == "doc_set_hash") out->doc_set_hash = val;
            else if (key == "kb_version") out->kb_version = val;
            else if (key == "index_type") out->index_type = val;
            else if (key == "embed_query_prefix") out->embed_query_prefix = val;
            else if (key == "embed_passage_prefix") out->embed_passage_prefix = val;
            else if (key == "embed_pooling") out->embed_pooling = val;
            else if (key == "embed_tokenizer") out->embed_tokenizer = val;
            else if (key == "embed_max_length") out->embed_max_length = std::stoi(val);
            else if (key == "chunk_tokens" || key == "chunk_size")
                out->chunk_size = std::stoull(val);
            else if (key == "overlap_tokens" || key == "overlap")
                out->overlap = std::stoull(val);
            else if (key == "num_chunks") out->num_chunks = std::stoull(val);
            else if (key == "num_vectors") out->num_vectors = std::stoull(val);
            else if (key == "num_docs") out->num_docs = std::stoull(val);
        } catch (...) {
            // 忽略畸形数值字段；Open 的尺寸校验会兜底。
        }
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// VectorStoreWriter —— 离线写入端
//
// 线程模型：非线程安全。AddDocMeta/AddChunk/Finalize 必须由同一个线程按顺序调用。
// 异常模型：底层 SQLite 错误以 std::runtime_error 抛出；RagBuilder::Build 捕获后
// 返回 0 统计，调用方应把该目录视为无效并从干净目录重建。
// ---------------------------------------------------------------------------

struct VectorStoreWriter::Impl {
    std::string dir;
    Manifest manifest;
    std::ofstream chunks;   // chunks.bin
    std::ofstream index;    // chunks.idx
    std::ofstream vectors;  // vectors.bin
    std::vector<std::string> sections;
    sqlite3* db = nullptr;  // metadata.db
    uint64_t chunk_cursor = 0;  // chunks.bin 中已写入的字节数
    uint64_t chunk_count = 0;   // 总块数
    uint64_t vector_count = 0;  // 向量数（与 chunk_count 相同）
    uint64_t doc_count = 0;     // 文档数
    bool in_transaction = false;  // Create 后开启，Finalize 提交

    ~Impl() {
        if (db) {
            // 构建中途异常/提前返回：回滚未提交的 docs/chunk_meta/FTS 写入，
            // 避免留下“半套”元数据（manifest 仍然是旧的，目录整体不可用）。
            if (in_transaction) sqlite3_exec(db, "ROLLBACK;", nullptr, nullptr, nullptr);
            sqlite3_close(db);
        }
    }
};

VectorStoreWriter::VectorStoreWriter() : impl_(std::make_unique<Impl>()) {}
VectorStoreWriter::~VectorStoreWriter() = default;

std::unique_ptr<VectorStoreWriter> VectorStoreWriter::Create(const std::string& dir,
                                                             const Manifest& manifest,
                                                             std::string* error) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        if (error) *error = "无法创建目录 " + dir + ": " + ec.message();
        return nullptr;
    }
    auto w = std::unique_ptr<VectorStoreWriter>(new VectorStoreWriter());
    w->impl_->dir = dir;
    w->impl_->manifest = manifest;

    // 重新建库时清掉上一次的 SQLite / FAISS 文件，避免旧数据或旧索引被误用。
    // （二进制文件随后以 trunc 方式打开，chunks.meta.txt / manifest 在 Finalize 覆盖。）
    fs::remove(fs::path(dir) / kDbName, ec);
    fs::remove(fs::path(dir) / kFaissName, ec);
    // 这些是“本次构建”的提交标记/产物；先删掉，构建失败时目录会明确无效，
    // 而不是留下旧 manifest 指向新半成品。
    fs::remove(fs::path(dir) / kManifestName, ec);
    fs::remove(fs::path(dir) / kChunkMetaName, ec);
    fs::remove(fs::path(dir) / "checksums.txt", ec);

    // 三个二进制文件都以截断方式打开。
    const auto open_out = [&](const char* name, std::ofstream& os) {
        os.open((fs::path(dir) / name).string(), std::ios::binary | std::ios::trunc);
        return os.good();
    };
    if (!open_out(kChunksName, w->impl_->chunks) ||
        !open_out(kIndexName, w->impl_->index) ||
        !open_out(kVectorsName, w->impl_->vectors)) {
        if (error) *error = "无法打开制品输出文件: " + dir;
        return nullptr;
    }

    // 打开 SQLite（新建），建表：docs + chunk_meta + chunks_fts（FTS5，CJK bigram）。
    try {
        const std::string db_path = (fs::path(dir) / kDbName).string();
        int rc = sqlite3_open(db_path.c_str(), &w->impl_->db);
        if (rc != SQLITE_OK) throw std::runtime_error(sqlite3_errmsg(w->impl_->db));
        ExecSql(w->impl_->db,
                "CREATE TABLE docs(doc_id INTEGER PRIMARY KEY,"
                " title TEXT NOT NULL DEFAULT '', author TEXT NOT NULL DEFAULT '',"
                " source_path TEXT NOT NULL DEFAULT '', mime TEXT NOT NULL DEFAULT '',"
                " file_size INTEGER NOT NULL DEFAULT 0, mtime INTEGER NOT NULL DEFAULT 0,"
                " ingest_time INTEGER NOT NULL DEFAULT 0);");
        // 通用 chunk 级元数据：key/value 行，供任意业务维度做 AND 等值过滤。
        ExecSql(w->impl_->db,
                "CREATE TABLE chunk_meta("
                " chunk_id INTEGER NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,"
                " PRIMARY KEY(chunk_id, key)) WITHOUT ROWID;");
        ExecSql(w->impl_->db,
                "CREATE INDEX chunk_meta_kv ON chunk_meta(key, value, chunk_id);");
        ExecSql(w->impl_->db,
                "CREATE VIRTUAL TABLE chunks_fts USING fts5(tokens, content='',"
                " tokenize='unicode61');");
        // 三张表都建好后开启一个大事务：30k 个 chunk × (FTS + chunk_meta)
        // 如果逐条自动提交，每条 INSERT 都会 fsync，构建会慢一个数量级。
        // 构建是一次性离线行为，崩溃后应整体重建，因此这里不做逐条持久化。
        ExecSql(w->impl_->db, "PRAGMA synchronous=OFF;");
        ExecSql(w->impl_->db, "BEGIN;");
        w->impl_->in_transaction = true;
    } catch (const std::exception& e) {
        if (w->impl_->db) sqlite3_close(w->impl_->db);
        w->impl_->db = nullptr;
        if (error) *error = std::string("创建 metadata.db 失败: ") + e.what();
        return nullptr;
    }
    return w;
}

void VectorStoreWriter::AddDocMeta(const Metadata& meta) {
    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "INSERT OR REPLACE INTO docs(doc_id,title,author,source_path,mime,file_size,mtime,"
        "ingest_time) VALUES(?,?,?,?,?,?,?,?);";
    if (sqlite3_prepare_v2(impl_->db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error(sqlite3_errmsg(impl_->db));
    }
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(meta.doc_id));
    sqlite3_bind_text(stmt, 2, meta.title.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, meta.author.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, meta.source_path.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, meta.mime.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 6, static_cast<sqlite3_int64>(meta.file_size));
    sqlite3_bind_int64(stmt, 7, meta.mtime_unix);
    sqlite3_bind_int64(stmt, 8, meta.ingest_time_unix);
    if (sqlite3_step(stmt) != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(impl_->db));
    sqlite3_finalize(stmt);
    ++impl_->doc_count;
}

// 写入一个 chunk。调用顺序必须是 chunk.id = 0,1,2,...（与向量行号一致）。
//
// 一次调用会写 4 处：
//   1) chunks.bin   —— 原始 UTF-8 文本（供运行时零拷贝返回）
//   2) chunks.idx   —— 32 字节定长位置记录（offset/len/doc/seq/page/flags）
//   3) vectors.bin  —— dim 个 float32（已 L2 归一化）
//   4) metadata.db  —— FTS5 token 串 + chunk_meta(key,value) 行
//
// 注意：chunk.meta.attributes 必须已经完成“文档级 + chunk 级”合并
// （合并逻辑在 RagBuilder 中，见 Rag.cpp），本函数只负责原样落库。
void VectorStoreWriter::AddChunk(const Chunk& chunk, const float* vec) {
    const int dim = impl_->manifest.dim;
    if (dim <= 0) throw std::runtime_error("AddChunk: manifest.dim 无效");
    if (!vec) throw std::runtime_error("AddChunk: 向量指针为空");
    if (static_cast<uint64_t>(chunk.id) != impl_->chunk_count) {
        throw std::runtime_error("AddChunk: chunk.id 必须从 0 连续递增");
    }
    const std::string& text = chunk.text;
    if (text.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("AddChunk: chunk 文本超过 uint32_t 长度上限");
    }

    // 1) 文本写入 chunks.bin。
    impl_->chunks.write(text.data(), static_cast<std::streamsize>(text.size()));

    // 2) 位置记录写入 chunks.idx。
    ChunkLocation loc;
    loc.offset = impl_->chunk_cursor;
    loc.length = static_cast<uint32_t>(text.size());
    loc.doc_id = chunk.meta.doc_id;
    loc.seq = chunk.seq;
    loc.page = chunk.meta.page;
    loc.page_end = chunk.meta.page_end > 0 ? chunk.meta.page_end : chunk.meta.page;
    loc.flags = EncodeChunkFlags(chunk.meta);
    impl_->index.write(reinterpret_cast<const char*>(&loc), sizeof(loc));

    // 3) 向量写入 vectors.bin。
    impl_->vectors.write(reinterpret_cast<const char*>(vec),
                         static_cast<std::streamsize>(sizeof(float) * dim));

    // 4) FTS5 索引：FtsTokenString 把 CJK 相邻两字 bigram、ASCII 按词切成空格分隔 token；
    //    unicode61 只负责按空格切分，不会把整串汉字当成一个 token。
    sqlite3_stmt* stmt = nullptr;
    const char* sql = "INSERT INTO chunks_fts(rowid, tokens) VALUES(?,?);";
    if (sqlite3_prepare_v2(impl_->db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error(sqlite3_errmsg(impl_->db));
    }
    const std::string tokens = FtsTokenString(text);
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(chunk.id));
    sqlite3_bind_text(stmt, 2, tokens.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(stmt) != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(impl_->db));
    sqlite3_finalize(stmt);

    // 5) 通用元数据：每个 chunk 的 attributes 逐行写入 chunk_meta。
    if (!chunk.meta.attributes.empty()) {
        const char* meta_sql =
            "INSERT OR REPLACE INTO chunk_meta(chunk_id,key,value) VALUES(?,?,?);";
        if (sqlite3_prepare_v2(impl_->db, meta_sql, -1, &stmt, nullptr) != SQLITE_OK) {
            throw std::runtime_error(sqlite3_errmsg(impl_->db));
        }
        for (const auto& kv : chunk.meta.attributes) {
            sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(chunk.id));
            sqlite3_bind_text(stmt, 2, kv.first.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 3, kv.second.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(stmt) != SQLITE_DONE) {
                sqlite3_finalize(stmt);
                throw std::runtime_error(sqlite3_errmsg(impl_->db));
            }
            sqlite3_reset(stmt);
        }
        sqlite3_finalize(stmt);
    }

    impl_->chunk_cursor += text.size();
    ++impl_->chunk_count;
    ++impl_->vector_count;
    impl_->sections.push_back(chunk.meta.section_path);
}

// 完成写入：flush 二进制、写 chunks.meta.txt、提交数据库、最后写 manifest。
//
// 为什么 manifest 最后写：读者以 manifest 为“制品完整”的标志。只要 manifest
// 还是旧的，新二进制即使写了一半也不会被当作有效版本。
// 但请注意：本函数不是原子发布——manifest 覆盖的瞬间，旧 mmap 读者仍可能
// 持有旧文件描述；再次强调不要在服务运行期间对同一目录重建。
bool VectorStoreWriter::Finalize(std::string* error) {
    Impl& im = *impl_;
    im.chunks.flush();
    im.index.flush();
    im.vectors.flush();
    if (!im.chunks.good() || !im.index.good() || !im.vectors.good()) {
        if (error) *error = "写入 chunks.bin / chunks.idx / vectors.bin 失败";
        return false;
    }
    im.chunks.close();
    im.index.close();
    im.vectors.close();

    if (im.sections.size() != im.chunk_count || im.vector_count != im.chunk_count) {
        if (error) *error = "制品不完整：chunk 数与向量数不一致";
        return false;
    }

    // 写出每块的标题层级。
    {
        std::ofstream os((fs::path(im.dir) / kChunkMetaName).string(),
                         std::ios::binary | std::ios::trunc);
        for (std::size_t i = 0; i < im.sections.size(); ++i) {
            os << i << '\t' << Sanitize(im.sections[i]) << '\n';
        }
        if (!os.good()) {
            if (error) *error = "写入 chunks.meta.txt 失败";
            return false;
        }
    }

    // 提交事务并关闭 SQLite（docs + chunk_meta + chunks_fts 已在其中）。
    // 必须在写 manifest 之前提交：manifest 是“制品完整”的标记，
    // 只有数据库落盘成功后，读者才可能看到新 manifest。
    if (im.db) {
        if (im.in_transaction) {
            try {
                ExecSql(im.db, "COMMIT;");
                im.in_transaction = false;
            } catch (const std::exception& e) {
                if (error) *error = std::string("提交 metadata.db 失败: ") + e.what();
                return false;
            }
        }
        sqlite3_close(im.db);
        im.db = nullptr;
    }

    // 写出清单，并把最终计数回填进去。
    im.manifest.num_chunks = im.chunk_count;
    im.manifest.num_vectors = im.vector_count;
    im.manifest.num_docs = im.doc_count;
    {
        std::ofstream os((fs::path(im.dir) / kManifestName).string(),
                         std::ios::binary | std::ios::trunc);
        os << "format_version=" << im.manifest.format_version << '\n'
           << "dim=" << im.manifest.dim << '\n'
           << "embedder=" << im.manifest.embedder << '\n'
           << "chunker=" << im.manifest.chunker << '\n'
           << "chunker_ver=" << Sanitize(im.manifest.chunker_ver) << '\n'
           << "fts_ver=" << Sanitize(im.manifest.fts_ver) << '\n'
           << "model_sha=" << Sanitize(im.manifest.model_sha) << '\n'
           << "tokenizer_sha=" << Sanitize(im.manifest.tokenizer_sha) << '\n'
           << "doc_set_hash=" << Sanitize(im.manifest.doc_set_hash) << '\n'
           << "kb_version=" << Sanitize(im.manifest.kb_version) << '\n'
           << "index_type=" << im.manifest.index_type << '\n'
           << "embed_query_prefix=" << Sanitize(im.manifest.embed_query_prefix) << '\n'
           << "embed_passage_prefix=" << Sanitize(im.manifest.embed_passage_prefix) << '\n'
           << "embed_pooling=" << im.manifest.embed_pooling << '\n'
           << "embed_tokenizer=" << Sanitize(im.manifest.embed_tokenizer) << '\n'
           << "embed_max_length=" << im.manifest.embed_max_length << '\n'
           << "chunk_tokens=" << im.manifest.chunk_size << '\n'
           << "overlap_tokens=" << im.manifest.overlap << '\n'
           << "chunk_size=" << im.manifest.chunk_size << '\n'
           << "overlap=" << im.manifest.overlap << '\n'
           << "num_chunks=" << im.manifest.num_chunks << '\n'
           << "num_vectors=" << im.manifest.num_vectors << '\n'
           << "num_docs=" << im.manifest.num_docs << '\n';
        if (!os.good()) {
            if (error) *error = "写入清单失败";
            return false;
        }
    }
    // manifest 写完后生成 checksums.txt（包含 manifest 自身与所有数据文件）。
    // 发布器会 fsync 整个临时目录，再 rename + 更新 CURRENT。
    if (!WriteChecksumsFile(im.dir, error)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// VectorStore —— 只读读取端
//
// 线程安全：下面的 getter 只读内存/mmap，不加锁；SearchBM25/attributes/filters
// 通过连接池串行化对单个 SQLite 连接的使用。连接池大小可由 OpenOptions 配置。
// ---------------------------------------------------------------------------

std::string_view VectorStore::chunk_text(ChunkId id) const {
    if (!chunks_file_.valid() || id >= locations_.size()) return {};
    const ChunkLocation& l = locations_[id];
    if (l.offset + l.length > chunks_file_.size()) return {};
    // 直接返回指向 mmap 区域的视图，零拷贝。
    return std::string_view(chunks_file_.data() + l.offset, l.length);
}

DocId VectorStore::chunk_doc(ChunkId id) const {
    return id < locations_.size() ? locations_[id].doc_id : kInvalidDoc;
}

uint32_t VectorStore::chunk_seq(ChunkId id) const {
    return id < locations_.size() ? locations_[id].seq : 0;
}

std::string_view VectorStore::chunk_section(ChunkId id) const {
    return id < sections_.size() ? std::string_view(sections_[id]) : std::string_view{};
}

int32_t VectorStore::chunk_page(ChunkId id) const {
    return id < locations_.size() ? locations_[id].page : 0;
}

int32_t VectorStore::chunk_page_end(ChunkId id) const {
    return id < locations_.size() ? locations_[id].page_end : 0;
}

uint32_t VectorStore::chunk_flags(ChunkId id) const {
    return id < locations_.size() ? locations_[id].flags : 0u;
}

void VectorStore::SearchVectorsFiltered(const float* query, int topk,
                                        const std::function<bool(ChunkId)>& keep,
                                        std::vector<Neighbor>& out) const {
    out.clear();
    if (!query || !keep || topk <= 0 || !vectors_file_.valid() || manifest_.dim <= 0) return;

    // 有过滤时的精确向量检索：直接扫描 vectors.bin，对每个通过 keep() 的
    // chunk 计算内积，再用 nth_element 取 topk。
    //
    // 为什么不用 FAISS 的全局 top-k：过滤后可能只剩很少候选，先取全局 top-k
    // 再过滤会导致候选不足。代价是 O(N*dim)；30k chunk 可接受，百万级需分区索引。
    const std::size_t dim = static_cast<std::size_t>(manifest_.dim);
    const auto* base = reinterpret_cast<const float*>(vectors_file_.data());
    std::vector<Neighbor> all;
    all.reserve(chunk_count_);
    for (std::size_t i = 0; i < chunk_count_; ++i) {
        if (!keep(static_cast<ChunkId>(i))) continue;
        const float* v = base + i * dim;
        float score = 0.0f;
        for (std::size_t d = 0; d < dim; ++d) score += query[d] * v[d];
        all.push_back({static_cast<uint32_t>(i), score});
    }
    if (all.empty()) return;

    const std::size_t k = static_cast<std::size_t>(topk);
    if (all.size() > k) {
        std::nth_element(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(),
                         [](const Neighbor& a, const Neighbor& b) { return a.score > b.score; });
        all.resize(k);
    }
    std::sort(all.begin(), all.end(),
              [](const Neighbor& a, const Neighbor& b) { return a.score > b.score; });
    out = std::move(all);
}

sqlite3* VectorStore::AcquireDb() const {
    std::unique_lock<std::mutex> lock(db_mutex_);
    db_cv_.wait(lock, [this] { return !db_pool_.empty(); });
    sqlite3* db = db_pool_.back();
    db_pool_.pop_back();
    return db;
}

void VectorStore::ReleaseDb(sqlite3* db) const {
    if (!db) return;
    {
        std::lock_guard<std::mutex> lock(db_mutex_);
        db_pool_.push_back(db);
    }
    db_cv_.notify_one();
}

const Metadata& VectorStore::doc_meta(DocId id) const {
    static const Metadata kEmpty{};
    return id < docs_.size() ? docs_[id] : kEmpty;
}

VectorStore::AttributeMap VectorStore::chunk_attributes(ChunkId id) const {
    AttributeMap out;
    if (id >= chunk_count_) return out;
    sqlite3* db = AcquireDb();
    if (!db) return out;
    struct Release {
        const VectorStore* self;
        sqlite3* db;
        ~Release() { self->ReleaseDb(db); }
    } release{this, db};

    sqlite3_stmt* stmt = nullptr;
    const char* sql = "SELECT key,value FROM chunk_meta WHERE chunk_id=?;";
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) return out;
    sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(id));
    const auto col_text = [](sqlite3_stmt* s, int i) -> std::string {
        const unsigned char* t = sqlite3_column_text(s, i);
        return t ? reinterpret_cast<const char*>(t) : std::string();
    };
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        out.emplace(col_text(stmt, 0), col_text(stmt, 1));
    }
    sqlite3_finalize(stmt);
    return out;
}

std::vector<VectorStore::AttributeMap> VectorStore::chunk_attributes_batch(
    const std::vector<ChunkId>& ids, std::string* error) const {
    if (error) error->clear();
    std::vector<AttributeMap> out(ids.size());
    if (ids.empty() || chunk_count_ == 0) return out;

    // 同一 chunk 可能出现多次（调用方未去重）：记录所有位置，一次填充。
    std::unordered_map<ChunkId, std::vector<std::size_t>> positions;
    positions.reserve(ids.size() * 2);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < chunk_count_) positions[ids[i]].push_back(i);
    }
    if (positions.empty()) return out;

    sqlite3* db = AcquireDb();
    if (!db) return out;
    struct Release {
        const VectorStore* self;
        sqlite3* db;
        ~Release() { self->ReleaseDb(db); }
    } release{this, db};

    std::vector<ChunkId> unique;
    unique.reserve(positions.size());
    for (const auto& kv : positions) unique.push_back(kv.first);

    // SQLite 默认最多 999 个绑定变量；400 留足余量。
    constexpr std::size_t kBatch = 400;
    const auto col_text = [](sqlite3_stmt* s, int i) -> std::string {
        const unsigned char* t = sqlite3_column_text(s, i);
        return t ? reinterpret_cast<const char*>(t) : std::string();
    };
    for (std::size_t begin = 0; begin < unique.size(); begin += kBatch) {
        const std::size_t end = std::min(begin + kBatch, unique.size());
        std::string sql = "SELECT chunk_id,key,value FROM chunk_meta WHERE chunk_id IN (";
        for (std::size_t i = begin; i < end; ++i) {
            if (i != begin) sql += ',';
            sql += '?';
        }
        sql += ");";

        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) {
            if (error) *error = std::string("chunk_attributes_batch: ") + sqlite3_errmsg(db);
            continue;
        }
        for (std::size_t i = begin; i < end; ++i) {
            sqlite3_bind_int64(stmt, static_cast<int>(i - begin + 1),
                               static_cast<sqlite3_int64>(unique[i]));
        }
        int rc = SQLITE_OK;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            const ChunkId cid =
                static_cast<ChunkId>(sqlite3_column_int64(stmt, 0));
            const auto it = positions.find(cid);
            if (it == positions.end()) continue;
            const std::string key = col_text(stmt, 1);
            const std::string value = col_text(stmt, 2);
            for (std::size_t idx : it->second) out[idx].emplace(key, value);
        }
        if (rc != SQLITE_DONE && error) {
            *error = std::string("chunk_attributes_batch: ") + sqlite3_errmsg(db);
        }
        sqlite3_finalize(stmt);
    }
    return out;
}

// 通用 metadata 过滤：对每个 key 查一次 chunk_meta，再对所有结果求交集。
//
// 语义：AND 等值；任一 key/value 不存在 → 返回空（调用方据此返回空结果）。
// 复杂度：每个 key 一次索引扫描 + O(结果集) 交集；结果按 chunk_id 升序。
//
// 注意：这返回的是“允许的 chunk 集合”，Retriever 会把它用于
//   * 向量侧精确扫描（SearchVectorsFiltered）
//   * BM25 结果的后过滤
// 对于非常常见的属性值（如 subject=history 覆盖大部分 chunk），集合可能很大，
// 此时内存与扫描成本都会上升；大规模语料应改用分区索引/FAISS IDSelector。
std::vector<ChunkId> VectorStore::FilterChunks(const AttributeMap& filters) const {
    std::vector<ChunkId> result;
    if (filters.empty() || chunk_count_ == 0) return result;

    sqlite3* db = AcquireDb();
    if (!db) return result;
    struct Release {
        const VectorStore* self;
        sqlite3* db;
        ~Release() { self->ReleaseDb(db); }
    } release{this, db};

    sqlite3_stmt* stmt = nullptr;
    const char* sql =
        "SELECT chunk_id FROM chunk_meta WHERE key=? AND value=? ORDER BY chunk_id;";
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) return result;

    bool first = true;
    for (const auto& kv : filters) {
        std::vector<ChunkId> ids;
        sqlite3_reset(stmt);
        sqlite3_clear_bindings(stmt);
        sqlite3_bind_text(stmt, 1, kv.first.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, kv.second.c_str(), -1, SQLITE_TRANSIENT);
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            ids.push_back(static_cast<ChunkId>(sqlite3_column_int64(stmt, 0)));
        }
        if (first) {
            result = std::move(ids);
            first = false;
        } else {
            // 两个有序数组求交集。
            std::vector<ChunkId> inter;
            inter.reserve(std::min(result.size(), ids.size()));
            std::set_intersection(result.begin(), result.end(), ids.begin(), ids.end(),
                                  std::back_inserter(inter));
            result.swap(inter);
        }
        if (result.empty()) break;
    }
    sqlite3_finalize(stmt);
    return result;
}

VectorStore::~VectorStore() {
    std::lock_guard<std::mutex> lock(db_mutex_);
    for (sqlite3* db : db_pool_) {
        if (db) sqlite3_close(db);
    }
    db_pool_.clear();
}

// FTS5 BM25 查询。
//
// match_query 必须是已经用 BuildMatchQuery（Retriever.cpp）构造好的
// `"tok1" OR "tok2" ...` 串；本函数不负责分词，也不做转义。
// 返回 (chunk_id, -bm25) —— FTS5 的 bm25() 越小越相关，取反后越大越相关。
// limit 由调用方控制；有 metadata 过滤时调用方会传一个很大的上限，
// 然后在 C++ 侧过滤（见 Retriever::Retrieve）。
void VectorStore::SearchBM25(const std::string& match_query, int limit,
                             std::vector<std::pair<uint32_t, float>>& out,
                             std::string* error) const {
    if (error) error->clear();
    out.clear();
    if (match_query.empty() || limit <= 0) return;

    sqlite3* db = AcquireDb();
    if (!db) {
        if (error) *error = "SearchBM25: 无法获取 SQLite 连接";
        return;
    }
    struct Release {
        const VectorStore* self;
        sqlite3* db;
        ~Release() { self->ReleaseDb(db); }
    } release{this, db};

    const char* sql =
        "SELECT rowid, bm25(chunks_fts) FROM chunks_fts"
        " WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        if (error) *error = std::string("SearchBM25: ") + sqlite3_errmsg(db);
        return;
    }
    sqlite3_bind_text(stmt, 1, match_query.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, limit);
    int rc = SQLITE_OK;
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const uint32_t id = static_cast<uint32_t>(sqlite3_column_int64(stmt, 0));
        // bm25 为负（越小越相关），取反得到「越大越相关」。
        const float score = -static_cast<float>(sqlite3_column_double(stmt, 1));
        out.emplace_back(id, score);
    }
    if (rc != SQLITE_DONE && error) {
        *error = std::string("SearchBM25: ") + sqlite3_errmsg(db);
    }
    sqlite3_finalize(stmt);
}

bool VectorStore::ReadManifest(const std::string& dir, Manifest* out,
                               std::string* error) {
    if (!out) {
        if (error) *error = "ReadManifest: out 为空";
        return false;
    }
    std::string text;
    if (!ReadWholeFile((fs::path(dir) / kManifestName).string(), text, error)) return false;
    *out = Manifest{};
    ParseManifestText(text, out);
    if (out->dim <= 0) {
        if (error) *error = "清单无效（dim <= 0）: " + dir;
        return false;
    }
    return true;
}

std::unique_ptr<VectorStore> VectorStore::Open(const std::string& dir, std::string* error) {
    return Open(dir, OpenOptions{}, error);
}

// 打开一个只读制品。
//
// 校验顺序刻意设计为“先便宜后昂贵”：
//   manifest → 向量文件尺寸 → 索引尺寸 → 文本/idx 尺寸 → SQLite 表。
// 任何一步失败都返回 nullptr，并保留 error 给上层输出。
//
// 兼容性：当前只接受 format_version == 3。更老的 v2 没有 chunk_meta；
// 未来的 v4 可能改 schema，不能假设向后兼容。要求精确匹配，避免
// “未知版本被当成 v3 读取”导致静默错读。
std::unique_ptr<VectorStore> VectorStore::Open(const std::string& dir,
                                               const OpenOptions& options,
                                               std::string* error) {
    auto a = std::unique_ptr<VectorStore>(new VectorStore());
    const fs::path base(dir);

    // 1) 解析清单。
    std::string manifest_text;
    if (!ReadWholeFile((base / kManifestName).string(), manifest_text, error)) return nullptr;
    ParseManifestText(manifest_text, &a->manifest_);
    if (a->manifest_.dim <= 0) {
        if (error) *error = "清单无效（dim <= 0）: " + dir;
        return nullptr;
    }
    // v3 约定：所有块都有向量，num_chunks == num_vectors；元数据在 chunk_meta 表。
    if (a->manifest_.format_version != 3) {
        if (error) *error = "不支持的制品版本（需要 format_version == 3）: " + dir;
        return nullptr;
    }
    // 兼容旧制品：无 num_vectors 时视为全部块；v2 要求块数 == 向量数。
    if (a->manifest_.num_vectors == 0) a->manifest_.num_vectors = a->manifest_.num_chunks;
    if (a->manifest_.num_chunks != a->manifest_.num_vectors) {
        if (error) *error = "清单不一致：num_chunks != num_vectors";
        return nullptr;
    }
    a->vector_count_ = static_cast<std::size_t>(a->manifest_.num_vectors);

    // 2) mmap 向量文件，并校验尺寸与清单一致。
    a->vectors_file_ = MappedFile::OpenReadOnly((base / kVectorsName).string(), error);
    if (!a->vectors_file_.valid()) return nullptr;
    const std::size_t expected = static_cast<std::size_t>(a->manifest_.num_vectors) *
                                 static_cast<std::size_t>(a->manifest_.dim) * sizeof(float);
    if (a->vectors_file_.size() != expected) {
        if (error) *error = "vectors.bin 尺寸不匹配";
        return nullptr;
    }
    const fs::path faiss_path = base / kFaissName;
    std::error_code fec;
    const bool has_faiss = fs::exists(faiss_path, fec);
    if (a->manifest_.index_type == "hnsw") {
        a->index_ = MakeFaissVectorIndex(faiss_path.string(), error);
        if (!a->index_) return nullptr;
    } else if (has_faiss) {
        // flat 制品带 FAISS 文件时优先用 FAISS；未编译 FAISS / 文件损坏时回退到内置 flat。
        std::string faiss_error;
        a->index_ = MakeFaissVectorIndex(faiss_path.string(), &faiss_error);
        if (!a->index_) {
            a->index_ = MakeFlatVectorIndex(
                reinterpret_cast<const float*>(a->vectors_file_.data()),
                static_cast<std::size_t>(a->manifest_.num_vectors), a->manifest_.dim);
        }
    } else {
        a->index_ = MakeFlatVectorIndex(reinterpret_cast<const float*>(a->vectors_file_.data()),
                                        static_cast<std::size_t>(a->manifest_.num_vectors),
                                        a->manifest_.dim);
    }
    if (!a->index_) return nullptr;
    if (a->index_->dim() != a->manifest_.dim ||
        a->index_->size() != static_cast<std::size_t>(a->manifest_.num_vectors)) {
        if (error) *error = "向量索引尺寸与清单不匹配";
        return nullptr;
    }

    // 3) mmap 文本文件。
    a->chunks_file_ = MappedFile::OpenReadOnly((base / kChunksName).string(), error);
    if (!a->chunks_file_.valid()) return nullptr;

    // 4) 载入位置记录（小，直接读入内存）。
    std::string index_bytes;
    if (!ReadWholeFile((base / kIndexName).string(), index_bytes, error)) return nullptr;
    if (index_bytes.size() != a->manifest_.num_chunks * sizeof(ChunkLocation)) {
        if (error) *error = "chunks.idx 尺寸不匹配";
        return nullptr;
    }
    a->chunk_count_ = static_cast<std::size_t>(a->manifest_.num_chunks);
    a->locations_.resize(a->chunk_count_);
    std::memcpy(a->locations_.data(), index_bytes.data(), index_bytes.size());

    // 5) 载入每块的标题层级。
    a->sections_.resize(a->chunk_count_);
    {
        std::string meta;
        if (ReadWholeFile((base / kChunkMetaName).string(), meta, nullptr)) {
            std::istringstream ss(meta);
            std::string l;
            while (std::getline(ss, l)) {
                const auto fields = SplitTabs(l);
                if (fields.size() >= 2) {
                    try {
                        const auto id = static_cast<std::size_t>(std::stoul(fields[0]));
                        if (id < a->sections_.size()) a->sections_[id] = fields[1];
                    } catch (...) {
                    }
                }
            }
        }
    }

    // 6) 打开只读 SQLite 连接池（metadata.db），并载入文档元数据。
    //    连接数 / mmap 大小可由服务配置；默认自动。
    {
        const unsigned hw = std::thread::hardware_concurrency();
        const std::size_t pool_size =
            options.sqlite_pool_size > 0
                ? std::clamp<std::size_t>(static_cast<std::size_t>(options.sqlite_pool_size), 1,
                                          64)
                : std::clamp<std::size_t>(hw ? hw : 4, 2, 16);
        const int mmap_mb = std::clamp(options.sqlite_mmap_mb > 0 ? options.sqlite_mmap_mb : 256,
                                       8, 1024);
        for (std::size_t i = 0; i < pool_size; ++i) {
            sqlite3* db = OpenReadOnlyDb(base / kDbName, error, mmap_mb);
            if (!db) {
                for (sqlite3* p : a->db_pool_) sqlite3_close(p);
                a->db_pool_.clear();
                return nullptr;
            }
            a->db_pool_.push_back(db);
        }
    }

    a->docs_.resize(static_cast<std::size_t>(a->manifest_.num_docs));
    bool docs_ok = false;
    {
        sqlite3* db = a->AcquireDb();
        struct Release {
            const VectorStore* self;
            sqlite3* db;
            ~Release() { self->ReleaseDb(db); }
        } release{&*a, db};

        sqlite3_stmt* stmt = nullptr;
        const char* sql =
            "SELECT doc_id,title,author,source_path,mime,file_size,mtime,ingest_time"
            " FROM docs;";
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
            docs_ok = true;
            const auto col_text = [](sqlite3_stmt* s, int i) -> std::string {
                const unsigned char* t = sqlite3_column_text(s, i);
                return t ? reinterpret_cast<const char*>(t) : std::string();
            };
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                const auto id = static_cast<std::size_t>(sqlite3_column_int64(stmt, 0));
                if (id >= a->docs_.size()) continue;
                Metadata& m = a->docs_[id];
                m.doc_id = static_cast<DocId>(id);
                m.title = col_text(stmt, 1);
                m.author = col_text(stmt, 2);
                m.source_path = col_text(stmt, 3);
                m.mime = col_text(stmt, 4);
                m.file_size = static_cast<uint64_t>(sqlite3_column_int64(stmt, 5));
                m.mtime_unix = sqlite3_column_int64(stmt, 6);
                m.ingest_time_unix = sqlite3_column_int64(stmt, 7);
            }
            sqlite3_finalize(stmt);
        }
    }
    if (!docs_ok) {
        if (error) *error = "metadata.db 缺少 docs 表或读取失败";
        return nullptr;
    }

    // v3 必须有 chunk_meta 表，否则通用过滤会静默失效。
    {
        sqlite3* db = a->AcquireDb();
        struct Release {
            const VectorStore* self;
            sqlite3* db;
            ~Release() { self->ReleaseDb(db); }
        } release{&*a, db};
        sqlite3_stmt* stmt = nullptr;
        const int rc = sqlite3_prepare_v2(db, "SELECT chunk_id FROM chunk_meta LIMIT 0;", -1,
                                          &stmt, nullptr);
        if (stmt) sqlite3_finalize(stmt);
        if (rc != SQLITE_OK) {
            if (error) *error = "metadata.db 缺少 chunk_meta 表（需要 format_version >= 3）";
            return nullptr;
        }
    }

    // FTS5 表缺失时 BM25 会静默失效，这里在打开阶段直接报错。
    {
        sqlite3* db = a->AcquireDb();
        struct Release {
            const VectorStore* self;
            sqlite3* db;
            ~Release() { self->ReleaseDb(db); }
        } release{&*a, db};
        sqlite3_stmt* stmt = nullptr;
        const int rc =
            sqlite3_prepare_v2(db, "SELECT rowid FROM chunks_fts LIMIT 0;", -1, &stmt, nullptr);
        if (stmt) sqlite3_finalize(stmt);
        if (rc != SQLITE_OK) {
            if (error) *error = "metadata.db 缺少 chunks_fts 表";
            return nullptr;
        }
    }

    return a;
}

}  // namespace boji
