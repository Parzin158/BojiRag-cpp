// boji：用于构建与查询 BojiRag 制品的命令行入口。
//
//   boji build  <输入> <输出目录> [--chunk N] [--overlap N] [--dim N]
//               [--chunker recursive] [--index flat|hnsw]
//               [--hnsw-m N] [--embed-model hash|onnx:<路径>] [--tokenizer <路径>]
//               [--max-length N] [--embed-batch N] [--intra-op N] [--inter-op N]
//               [--meta key=value]... [--publish versioned|direct] [--keep N]
//   boji search <制品目录> <查询...> [--k N] [--rerank]
//               [--bm25-only | --vector-only] [--ids] [--meta key=value]...
//               [--min-vector-score F] [--min-bm25-score F]
//               [--embed-model onnx:<路径>] [--tokenizer <路径>]
//               [--reranker-model onnx:<路径>] [--reranker-tokenizer <路径>]
//   boji info   <制品目录>
//   boji verify <制品目录|发布根>
//   boji selfcheck <制品目录> [--embed-model onnx:<路径>] [--tokenizer <路径>]
//                  [--min-pos 0.7] [--max-neg 0.4]
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "boji/Artifact.h"
#include "boji/Rag.h"
#include "boji/Sha256.h"

namespace fs = std::filesystem;
using namespace boji;

namespace {

// 解析“artifact 目录或发布根”：如果目录里有 CURRENT，就按版本发布布局解析。
bool ResolveArtifactArg(const std::string& arg, std::string* out, std::string* error) {
    std::error_code ec;
    if (fs::exists(fs::path(arg) / "CURRENT", ec)) {
        return ResolveCurrentArtifact(arg, out, nullptr, error);
    }
    *out = arg;
    return true;
}

// 当前支持的文件扩展名（docx 由内置 OOXML 解析器处理，pdf 需启用 PDFium）。
// 收集结果最终会按路径排序（见 CollectInputs），因此同一批文件重复构建时
// doc_id / chunk_id / kb_version 稳定。
std::vector<std::string> SupportedExtensions() {
    std::vector<std::string> exts = {".txt", ".md", ".markdown", ".text", ".csv", ".docx"};
#if defined(BOJI_WITH_PDFIUM)
    exts.push_back(".pdf");
#endif
    return exts;
}

// 收集输入：单文件直接返回；目录则递归收集受支持的扩展名。
//
// 输出目录可能位于输入目录内（例如 `boji build ./docs ./docs/out`）；
// 必须显式排除 out_dir，否则第二次构建会把 manifest.txt / chunks.meta.txt
// 当成普通文档再次入库，污染语料并让 kb_version 抖动。
// 结果按路径排序，保证同一批文件重复构建时 doc_id / kb_version 稳定。
std::vector<std::string> CollectInputs(const std::string& path,
                                       const std::string& exclude_dir = {}) {
    std::vector<std::string> files;
    const fs::path p(path);
    std::error_code ec;
    if (fs::is_regular_file(p, ec)) {
        files.push_back(p.string());
        return files;
    }
    if (!fs::is_directory(p, ec)) return files;

    std::string exclude;
    if (!exclude_dir.empty()) {
        exclude = fs::absolute(exclude_dir, ec).lexically_normal().string();
        if (ec) exclude.clear();
        if (!exclude.empty() && exclude.back() != fs::path::preferred_separator) {
            exclude.push_back(fs::path::preferred_separator);
        }
    }
    const auto normalize = [](std::string s) {
#if defined(_WIN32)
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
#endif
        return s;
    };
    const std::string exclude_norm = normalize(exclude);

    for (const auto& entry : fs::recursive_directory_iterator(p, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        if (!exclude_norm.empty()) {
            const std::string abs =
                normalize(fs::absolute(entry.path(), ec).lexically_normal().string());
            if (!ec && abs.rfind(exclude_norm, 0) == 0) continue;
        }
        std::string ext = entry.path().extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const std::string& ok : SupportedExtensions()) {
            if (ext == ok) {
                files.push_back(entry.path().string());
                break;
            }
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

// args[0] == "build"
//
// 参数解析是“固定成对”的：从 args[3] 开始每次取 flag+value，
// 因此不支持无值开关；--meta 可以重复（每次一个 key=value）。
// 解析失败/未知参数只打印警告，不会终止构建（可能掩盖拼写错误）。
int RunBuild(const std::vector<std::string>& args) {
    if (args.size() < 3) {
        std::cerr << "用法: boji build <输入> <输出目录> [--chunk N] [--overlap N] [--dim N]"
                     " [--chunker recursive] [--index flat|hnsw] [--hnsw-m N]"
                     " [--embed-model hash|onnx:<路径>] [--tokenizer <路径>] [--max-length N]"
                     " [--pooling cls|mean] [--query-prefix S] [--passage-prefix S]"
                     " [--embed-batch N] [--intra-op N] [--inter-op N]"
                     " [--meta key=value]... [--publish versioned|direct] [--keep N]\n";
        return 2;
    }
    RagConfig cfg;
    const std::string input = args[1];
    const std::string out_dir = args[2];
    std::string publish = "versioned";  // 方案 A：默认写版本目录 + CURRENT
    int keep_versions = 2;
    std::map<std::string, std::string> attributes;
    for (std::size_t i = 3; i + 1 < args.size(); i += 2) {
        const std::string& flag = args[i];
        const std::string& val = args[i + 1];
        if (flag == "--chunk") cfg.chunk.target_tokens = std::stoul(val);
        else if (flag == "--overlap") cfg.chunk.overlap_tokens = std::stoul(val);
        else if (flag == "--dim") cfg.embed.dim = std::stoi(val);
        else if (flag == "--chunker") cfg.chunker = val;
        else if (flag == "--index") cfg.index = val;
        else if (flag == "--hnsw-m") cfg.hnsw_m = std::stoi(val);
        else if (flag == "--embed-model") cfg.embed.model = val;
        else if (flag == "--tokenizer") cfg.embed.tokenizer = val;
        else if (flag == "--max-length") cfg.embed.max_length = std::stoi(val);
        else if (flag == "--pooling") cfg.embed.pooling = val;
        else if (flag == "--query-prefix") cfg.embed.query_prefix = val;
        else if (flag == "--passage-prefix") cfg.embed.passage_prefix = val;
        else if (flag == "--embed-batch") cfg.embed.batch = std::stoi(val);
        else if (flag == "--intra-op") cfg.embed.intra_op_threads = std::stoi(val);
        else if (flag == "--inter-op") cfg.embed.inter_op_threads = std::stoi(val);
        else if (flag == "--meta") {
            const auto eq = val.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::cerr << "--meta 需要 key=value: " << val << "\n";
                return 2;
            }
            attributes[val.substr(0, eq)] = val.substr(eq + 1);
        } else if (flag == "--publish") {
            publish = val;
        } else if (flag == "--keep") {
            keep_versions = std::stoi(val);
        } else std::cerr << "忽略未知参数: " << flag << "\n";
    }

    RagBuilder builder(cfg);
    builder.SetDefaultAttributes(std::move(attributes));
    std::string err;
    const auto files = CollectInputs(input, out_dir);
    if (files.empty()) {
        std::cerr << "在 " << input << " 下没有找到受支持的输入文件\n";
        return 1;
    }
    for (const std::string& f : files) {
        if (!builder.AddFile(f, &err)) std::cerr << "跳过 " << f << ": " << err << "\n";
    }

    BuildStats stats;
    std::string artifact_out = out_dir;
    std::string temp_dir;
    try {
        if (publish == "versioned") {
            const fs::path artifacts = fs::path(out_dir) / "artifacts";
            std::error_code ec;
            fs::create_directories(artifacts, ec);
            if (ec) {
                std::cerr << "创建 artifacts 目录失败: " << ec.message() << "\n";
                return 1;
            }
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            temp_dir = (artifacts / (".tmp-" + std::to_string(stamp))).string();
            fs::remove_all(temp_dir, ec);
            stats = builder.Build(temp_dir, &err);
            if (stats.chunks == 0) {
                std::cerr << "构建失败: " << err << "\n";
                fs::remove_all(temp_dir, ec);
                return 1;
            }
            if (!PublishArtifact(out_dir, temp_dir, stats.kb_version, keep_versions, &err)) {
                std::cerr << "发布失败: " << err << "\n";
                fs::remove_all(temp_dir, ec);
                return 1;
            }
            artifact_out = (fs::path(out_dir) / "artifacts" /
                            ("artifact-" + stats.kb_version)).string();
        } else if (publish == "direct") {
            stats = builder.Build(out_dir, &err);
        } else {
            std::cerr << "--publish 只支持 versioned|direct\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "构建异常: " << e.what() << "\n";
        if (!temp_dir.empty()) fs::remove_all(temp_dir);
        return 1;
    }
    if (stats.chunks == 0) {
        std::cerr << "构建失败: " << err << "\n";
        return 1;
    }
    std::cout << "已构建 " << stats.docs << " 个文档 / " << stats.chunks << " 个块，耗时 "
              << stats.seconds << "s -> " << artifact_out << "\n";
    if (publish == "versioned") {
        std::cout << "CURRENT -> " << out_dir << "/CURRENT (kb_version=" << stats.kb_version
                  << ")\n";
    }
    return 0;
}

// args[0] == "search"
//
// 查询词是“所有未识别的参数”按空格拼接；因此查询里如果出现 --foo
// 会被当成查询文本（而不是报错）。--meta 用于通用 metadata 过滤，
// 可重复；多个 --meta 之间是 AND。
//
// 注意：--k 没有上限校验，库层 Retriever 只做 max(0)，极大值会带来
// 不必要的堆分配；服务端 ragd 有 1..100 的 clamp。
int RunSearch(const std::vector<std::string>& args) {
    if (args.size() < 3) {
        std::cerr << "用法: boji search <制品目录> <查询...> [--k N] [--rerank]"
                     " [--bm25-only|--vector-only] [--ids] [--meta key=value]..."
                     " [--min-vector-score F] [--min-bm25-score F]"
                     " [--vector-weight F] [--bm25-weight F]"
                     " [--embed-model onnx:<路径>] [--tokenizer <路径>]"
                     " [--query-prefix S] [--pooling cls|mean]"
                     " [--reranker-model onnx:<路径>] [--reranker-tokenizer <路径>]\n";
        return 2;
    }
    std::string dir;
    std::string resolve_err;
    if (!ResolveArtifactArg(args[1], &dir, &resolve_err)) {
        std::cerr << "解析制品失败: " << resolve_err << "\n";
        return 1;
    }
    QueryOptions opts;
    // CLI 默认开启阈值（与 ragd 一致）：默认只过滤 <=0；可用负值关闭。
    opts.min_vector_score = 0.0f;
    opts.min_bm25_score = 0.0f;
    RagEngineConfig ec;
    std::string query;
    bool ids_only = false;
    for (std::size_t i = 2; i < args.size(); ++i) {
        const std::string& a = args[i];
        const bool has_val = i + 1 < args.size();
        if ((a == "--k" || a == "-k") && has_val) opts.top_k = std::stoi(args[++i]);
        else if (a == "--rerank") opts.rerank = true;
        else if (a == "--bm25-only") { opts.use_vector = false; opts.use_bm25 = true; }
        else if (a == "--vector-only") { opts.use_vector = true; opts.use_bm25 = false; }
        else if (a == "--ids") ids_only = true;
        else if (a == "--meta" && has_val) {
            const std::string kv = args[++i];
            const auto eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::cerr << "--meta 需要 key=value: " << kv << "\n";
                return 2;
            }
            opts.filters[kv.substr(0, eq)] = kv.substr(eq + 1);
        }
        else if (a == "--min-vector-score" && has_val) opts.min_vector_score = std::stof(args[++i]);
        else if (a == "--min-bm25-score" && has_val) opts.min_bm25_score = std::stof(args[++i]);
        else if (a == "--vector-weight" && has_val) opts.vector_weight = std::stof(args[++i]);
        else if (a == "--bm25-weight" && has_val) opts.bm25_weight = std::stof(args[++i]);
        else if (a == "--embed-model" && has_val) ec.embed_model = args[++i];
        else if (a == "--tokenizer" && has_val) ec.embed_tokenizer = args[++i];
        else if (a == "--max-length" && has_val) ec.embed_max_length = std::stoi(args[++i]);
        else if (a == "--query-prefix" && has_val) ec.embed_query_prefix = args[++i];
        else if (a == "--pooling" && has_val) ec.embed_pooling = args[++i];
        else if (a == "--reranker-model" && has_val) ec.reranker = args[++i];
        else if (a == "--reranker-tokenizer" && has_val) ec.reranker_tokenizer = args[++i];
        else {
            if (!query.empty()) query += ' ';
            query += a;
        }
    }

    std::string err;
    auto engine = RagEngine::Open(dir, ec, &err);
    if (!engine) {
        std::cerr << "打开失败: " << err << "\n";
        return 1;
    }
    QueryResult result;
    try {
        result = engine->Query(query, opts);
    } catch (const std::exception& e) {
        std::cerr << "查询失败: " << e.what() << "\n";
        return 1;
    }
    if (ids_only) {
        for (const Hit& h : result.hits) std::cout << h.chunk_id << "\n";
        return 0;
    }
    std::cout << "对 \"" << query << "\" 命中 " << result.hits.size() << " 条"
              << (opts.rerank ? "（已重排）" : "") << "\n";
    int rank = 0;
    for (const Hit& h : result.hits) {
        std::cout << "\n#" << ++rank << "  得分=" << h.score << "  向量=" << h.vector_score
                  << "  BM25=" << h.bm25_score << "\n"
                  << "    文档: " << h.book << "  (" << h.source_path << ")";
        if (h.page > 0) {
            std::cout << "  第 " << h.page;
            if (h.page_end > h.page) std::cout << "-" << h.page_end;
            std::cout << " 页";
        }
        if (h.is_exercise || h.is_answer || h.is_example) {
            std::cout << "  [";
            if (h.is_exercise) std::cout << "习题";
            if (h.is_answer) std::cout << "答案";
            if (h.is_example) std::cout << "例题";
            std::cout << "]";
        }
        if (!h.attributes.empty()) {
            std::cout << "  {";
            bool first = true;
            for (const auto& kv : h.attributes) {
                if (!first) std::cout << ", ";
                std::cout << kv.first << "=" << kv.second;
                first = false;
            }
            std::cout << "}";
        }
        std::cout << "\n";
        if (!h.section_path.empty()) std::cout << "    章节: " << h.section_path << "\n";
        std::cout << "    " << std::string(h.text.substr(0, 160)) << "\n";
    }
    return 0;
}

// args[0] == "selfcheck"：同义/无关句余弦自检（需要 ONNX 嵌入模型）。
//
// 只验证“嵌入器输出方向是否合理”，不验证检索链路；阈值可通过
// --min-pos/--max-neg 调整。hash 嵌入器会直接拒绝（没有语义）。
int RunSelfCheck(const std::vector<std::string>& args) {
    if (args.size() < 2) {
        std::cerr << "用法: boji selfcheck <制品目录> [--embed-model onnx:<路径>]"
                     " [--tokenizer <路径>] [--min-pos 0.7] [--max-neg 0.4]\n";
        return 2;
    }
    std::string dir;
    std::string resolve_err;
    if (!ResolveArtifactArg(args[1], &dir, &resolve_err)) {
        std::cerr << "解析制品失败: " << resolve_err << "\n";
        return 1;
    }
    RagEngineConfig ec;
    float min_pos = 0.7f;
    float max_neg = 0.4f;
    for (std::size_t i = 2; i + 1 < args.size(); i += 2) {
        const std::string& flag = args[i];
        const std::string& val = args[i + 1];
        if (flag == "--embed-model") ec.embed_model = val;
        else if (flag == "--tokenizer") ec.embed_tokenizer = val;
        else if (flag == "--min-pos") min_pos = std::stof(val);
        else if (flag == "--max-neg") max_neg = std::stof(val);
        else std::cerr << "忽略未知参数: " << flag << "\n";
    }

    std::string err;
    auto engine = RagEngine::Open(dir, ec, &err);
    if (!engine) {
        std::cerr << "打开失败: " << err << "\n";
        return 1;
    }
    if (engine->embedder_name().rfind("onnx:", 0) != 0) {
        std::cerr << "selfcheck 需要 ONNX 嵌入模型；当前 embedder=" << engine->embedder_name()
                  << "\n";
        return 2;
    }

    struct Pair {
        const char* a;
        const char* b;
        bool similar;
    };
    static const Pair kPairs[] = {
        {"如何重置路由器", "路由器怎么恢复出厂设置", true},
        {"番茄炒蛋的做法", "路由器的复位按钮", false},
        {"reset the router", "restore the router to factory defaults", true},
        {"how to cook eggs", "network routing protocols", false},
    };

    std::vector<std::string_view> texts;
    for (const Pair& p : kPairs) {
        texts.emplace_back(p.a);
        texts.emplace_back(p.b);
    }
    std::vector<float> vecs;
    try {
        engine->EmbedBatch(texts, vecs);
    } catch (const std::exception& e) {
        std::cerr << "嵌入失败: " << e.what() << "\n";
        return 1;
    }
    const std::size_t dim = static_cast<std::size_t>(engine->manifest().dim);
    if (dim == 0 || vecs.size() != texts.size() * dim) {
        std::cerr << "嵌入输出尺寸异常\n";
        return 1;
    }

    int failures = 0;
    for (std::size_t i = 0; i < std::size(kPairs); ++i) {
        const float* a = vecs.data() + (i * 2) * dim;
        const float* b = a + dim;
        float dot = 0.0f;
        for (std::size_t k = 0; k < dim; ++k) dot += a[k] * b[k];
        const bool ok = kPairs[i].similar ? (dot >= min_pos) : (dot <= max_neg);
        std::cout << (ok ? "PASS" : "FAIL") << "  cos=" << dot << "  "
                  << (kPairs[i].similar ? "[同义] " : "[无关] ") << kPairs[i].a << " | "
                  << kPairs[i].b << "\n";
        if (!ok) ++failures;
    }
    if (failures == 0) {
        std::cout << "selfcheck 通过（同义 >= " << min_pos << "，无关 <= " << max_neg << "）\n";
        return 0;
    }
    std::cerr << failures << " 组未达阈值\n";
    return 1;
}

// args[0] == "info"：直接读制品（不加载嵌入/重排模型）。
// 适合在部署前检查 format_version/kb_version/index_type/fts_ver/数量。
int RunInfo(const std::vector<std::string>& args) {
    if (args.size() < 2) {
        std::cerr << "用法: boji info <制品目录>\n";
        return 2;
    }
    std::string dir;
    std::string resolve_err;
    if (!ResolveArtifactArg(args[1], &dir, &resolve_err)) {
        std::cerr << "解析制品失败: " << resolve_err << "\n";
        return 1;
    }
    std::string err;
    auto store = VectorStore::Open(dir, &err);
    if (!store) {
        std::cerr << "打开失败: " << err << "\n";
        return 1;
    }
    const Manifest& m = store->manifest();
    std::cout << "format_version=" << m.format_version << "\n"
              << "kb_version=" << m.kb_version << "\n"
              << "embedder=" << m.embedder << " (dim=" << m.dim << ")\n"
              << "chunker=" << m.chunker << " (size=" << m.chunk_size << ", overlap=" << m.overlap
              << ")\n"
              << "index_type=" << (m.index_type.empty() ? "flat" : m.index_type) << "\n"
              << "fts_ver=" << m.fts_ver << "\n"
              << "docs=" << m.num_docs << " chunks=" << m.num_chunks
              << " vectors=" << m.num_vectors << "\n";
    return 0;
}

int RunCli(const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "用法: boji <build|search|info|verify|selfcheck> ...\n";
        return 2;
    }
    const std::string& cmd = args[0];
    if (cmd == "build") return RunBuild(args);
    if (cmd == "search") return RunSearch(args);
    if (cmd == "info") return RunInfo(args);
    if (cmd == "selfcheck") return RunSelfCheck(args);
    if (cmd == "verify") {
        if (args.size() < 2) {
            std::cerr << "用法: boji verify <制品目录|发布根>\n";
            return 2;
        }
        std::string dir;
        std::string err;
        if (!ResolveArtifactArg(args[1], &dir, &err)) {
            std::cerr << "解析制品失败: " << err << "\n";
            return 1;
        }
        if (!VerifyArtifactChecksums(dir, &err)) {
            std::cerr << "校验失败: " << err << "\n";
            return 1;
        }
        // 如果参数是发布根，再校验 CURRENT 记录的 checksums_sha256。
        const std::string current_sha = CurrentChecksumsSha256(args[1]);
        if (!current_sha.empty()) {
            bool ok = false;
            const std::string actual = Sha256FileHex(
                (fs::path(dir) / "checksums.txt").string(), &ok);
            if (!ok || actual != current_sha) {
                std::cerr << "校验失败: CURRENT.checksums_sha256 不匹配\n";
                return 1;
            }
        }
        std::cout << "checksums OK: " << dir << "\n";
        return 0;
    }
    std::cerr << "未知命令: " << cmd << "\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
    return RunCli(args);
}
