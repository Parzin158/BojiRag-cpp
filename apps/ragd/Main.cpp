// boji_ragd：只读 RAG 服务（JSON-over-UDS / TCP）。
//
// 协议：4 字节大端长度 + UTF-8 JSON（详细字段见项目设计文档）
//   请求：{"v":1,"id":...,"op":"search|embed_batch|reload|health","params":{...}}
//
// 仅 Linux/Unix（POSIX socket）。
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "boji/Artifact.h"
#include "boji/Rag.h"
#include "boji/SafePromptField.h"
#include "boji/Snippet.h"

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace boji;

// ===========================================================================
// boji_ragd —— JSON-over-UDS/TCP 只读检索服务
// ===========================================================================
//
// 线程模型（默认 workers=2 / maxConnections=8 / queue=16）：
//
//   main/accept 线程
//      ├─ 每个客户端连接一个 ReadLoop 线程（只做分帧），登记到 g_readers；
//      │      退出时 shutdown + join，避免 detached UAF
//      │      └─ Task{conn, payload} → 有界 TaskQueue
//      └─ 固定 WorkerLoop 池（默认 2）
//             └─ HandleRequest（search/embed_batch/health/reload）
//                    └─ RagEngine（只读、多线程安全）
//
// 关键约束：
//   * 队列满 → 立即回 OVERLOADED，不阻塞 reader；
//   * 同一连接可能有多个在途请求，响应由 write_mu 串行化，客户端按 id 匹配；
//   * reload 与 search 共用 worker：reload 期间会少一个 worker；
//   * health 走独立 HealthLoop；reload 走独立 ControlLoop，不占推理 worker。
//
// 协议分帧：4 字节大端长度 + UTF-8 JSON；单帧上限 64MB。
// 安全：TCP 无 TLS/鉴权；UDS 依赖文件系统权限（本程序没有显式 chmod）。
//
// 已知缺陷（详见项目设计文档）：
//   * reader 线程 detached 且没有 socket 读超时，慢连接会长期占用连接名额；
//   * reload 使用 RequestGate 等待在途请求归零；先读 manifest 比对 SHA，再加载模型；
//   * 队列同时限制条数与字节；单帧默认 16MB（见 --queue-bytes-mb/--max-frame-mb）；
//   * 退出时 reader 线程可能仍阻塞在 recv，本文件用“故意不释放 state/queue”
//     的方式避免 use-after-free（进程随后退出，由 OS 回收）。

namespace {

// 默认单帧 16MB、队列总字节 64MB。旧实现是 64MB × 16 条，内存 DoS 风险太大。
constexpr std::size_t kDefaultMaxFrame = 16u * 1024u * 1024u;
constexpr std::size_t kDefaultQueueBytes = 64u * 1024u * 1024u;
constexpr int kDefaultRequestTimeoutMs = 4500;
constexpr std::size_t kMaxEmbedBatch = 256;

// steady_clock 的毫秒时间戳（进程内单调，适合做 deadline）。
std::uint64_t NowMs() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// deadline_ms == 0 表示不启用超时。
bool DeadlineExpired(std::uint64_t deadline_ms) {
    return deadline_ms != 0 && NowMs() >= deadline_ms;
}

std::atomic<bool> g_stop{false};
std::atomic<int> g_connections{0};

extern "C" void OnSignal(int) { g_stop.store(true); }

std::string Sv(std::string_view s) { return std::string(s.data(), s.size()); }

std::size_t Utf8PrefixBytes(std::string_view text, std::size_t max_chars) {
    std::size_t i = 0;
    std::size_t count = 0;
    while (i < text.size() && count < max_chars) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        std::size_t len = 1;
        if ((c >> 5) == 0x6) len = 2;
        else if ((c >> 4) == 0xE) len = 3;
        else if ((c >> 3) == 0x1E) len = 4;
        if (i + len > text.size()) len = 1;
        i += len;
        ++count;
    }
    return i;
}

// snippet ≤240 Unicode 字符；截断时保留省略号。
//
// 说明：
//   * 查询相关窗口由库层 Hit::snippet 提供；这里只是空值兜底（取开头）；
//   * 按 UTF-8 码点截断（Utf8PrefixBytes），不会切半个汉字；
//   * 非法 UTF-8 字节会被当成单字节字符，输出仍可能非法（调用方需保证文本合法）。
std::string Snippet(std::string_view text, std::size_t max_chars = 240) {
    if (max_chars == 0) return {};
    const std::size_t bytes = Utf8PrefixBytes(text, max_chars);
    if (bytes >= text.size()) return std::string(text);
    const std::size_t keep = max_chars > 1 ? max_chars - 1 : 0;
    return std::string(text.substr(0, Utf8PrefixBytes(text, keep))) + "…";
}

// 协议契约：chunk_id 固定为字符串形式（"c-001"），避免下游在
// 数字/字符串之间分叉。至少 3 位十进制，超过 999 时自然加宽。
std::string ChunkIdString(ChunkId id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "c-%03llu",
                  static_cast<unsigned long long>(id));
    return std::string(buf);
}

// 单 chunk 响应文本硬上限；正常 chunk_tokens=256 远低于此值，
// 仅防止外部 AddChunks 注入超大文本。snippet 仍单独 ≤240 字。
constexpr std::size_t kMaxResponseTextChars = 8192;
// 单请求输入上限：防止 tokenizer/ONNX 在超大 query/text 上长时间占用 worker。
constexpr std::size_t kMaxQueryChars = 4096;
constexpr std::size_t kMaxEmbedTextChars = 65536;

// ---------------------------------------------------------------------------
// 端点解析
// ---------------------------------------------------------------------------

struct Endpoint {
    bool is_unix = true;
    std::string path;   // UDS
    std::string host;   // TCP
    int port = 0;
};

bool ParseEndpoint(const std::string& s, Endpoint& ep, std::string& err) {
    if (s.rfind("uds://", 0) == 0 || s.rfind("unix://", 0) == 0) {
        ep.is_unix = true;
        ep.path = s.substr(s.find("://") + 3);
        if (ep.path.empty()) {
            err = "UDS 路径为空";
            return false;
        }
        return true;
    }
    if (s.rfind("tcp://", 0) == 0) {
        ep.is_unix = false;
        const std::string rest = s.substr(6);
        const std::size_t colon = rest.rfind(':');
        if (colon == std::string::npos) {
            err = "TCP 端点缺少端口: " + s;
            return false;
        }
        ep.host = rest.substr(0, colon);
        if (ep.host.empty()) ep.host = "0.0.0.0";
        try {
            ep.port = std::stoi(rest.substr(colon + 1));
        } catch (...) {
            err = "TCP 端口非法: " + s;
            return false;
        }
        if (ep.port <= 0 || ep.port > 65535) {
            err = "TCP 端口越界: " + s;
            return false;
        }
        return true;
    }
    // 裸路径按 UDS 处理。
    ep.is_unix = true;
    ep.path = s;
    return !ep.path.empty();
}

int ListenUnix(const std::string& path, std::string& err) {
    std::error_code ec;
    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);

    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        err = std::string("socket(AF_UNIX) 失败: ") + std::strerror(errno);
        return -1;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) {
        ::close(fd);
        err = "UDS 路径过长";
        return -1;
    }
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    ::unlink(path.c_str());
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        err = std::string("bind(UDS) 失败: ") + std::strerror(errno);
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 128) < 0) {
        err = std::string("listen(UDS) 失败: ") + std::strerror(errno);
        ::close(fd);
        return -1;
    }
    return fd;
}

int ListenTcp(const std::string& host, int port, std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port_s = std::to_string(port);
    const int rc = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), port_s.c_str(), &hints, &res);
    if (rc != 0) {
        err = std::string("getaddrinfo 失败: ") + gai_strerror(rc);
        return -1;
    }
    int fd = -1;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, 128) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) err = std::string("bind/listen(TCP) 失败: ") + std::strerror(errno);
    return fd;
}

// ---------------------------------------------------------------------------
// 分帧与 IO
// ---------------------------------------------------------------------------

// 等待 fd 可读/可写，直到绝对 deadline（steady_clock 毫秒）。
// 返回 false 表示超时/错误/挂断；调用方据此断开，避免 slowloris 永久占用 reader。
bool WaitFdUntil(int fd, short events, std::uint64_t deadline_ms) {
    for (;;) {
        const std::uint64_t now = NowMs();
        if (now >= deadline_ms) return false;
        const int remain = static_cast<int>(deadline_ms - now);
        pollfd p{fd, events, 0};
        const int rc = ::poll(&p, 1, remain);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        return (p.revents & events) != 0;
    }
}

enum class IoStatus { kOk, kTimeout, kClosed };

// 带总 deadline 的读：每次 poll 后非阻塞 recv，慢速滴流也不能延长总预算。
IoStatus ReadAllUntil(int fd, void* buf, std::size_t len,
                      std::uint64_t deadline_ms) {
    auto* p = static_cast<char*>(buf);
    while (len > 0) {
        if (!WaitFdUntil(fd, POLLIN, deadline_ms)) {
            return NowMs() >= deadline_ms ? IoStatus::kTimeout : IoStatus::kClosed;
        }
        const ssize_t n = ::recv(fd, p, len, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return IoStatus::kClosed;
        }
        if (n == 0) return IoStatus::kClosed;
        p += n;
        len -= static_cast<std::size_t>(n);
    }
    return IoStatus::kOk;
}

IoStatus WriteAllUntil(int fd, const void* buf, std::size_t len,
                       std::uint64_t deadline_ms) {
    auto* p = static_cast<const char*>(buf);
    while (len > 0) {
        if (!WaitFdUntil(fd, POLLOUT, deadline_ms)) {
            return NowMs() >= deadline_ms ? IoStatus::kTimeout : IoStatus::kClosed;
        }
        const ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return IoStatus::kClosed;
        }
        if (n == 0) return IoStatus::kClosed;
        p += n;
        len -= static_cast<std::size_t>(n);
    }
    return IoStatus::kOk;
}

enum class FrameStatus { kOk, kClosed, kTooLarge, kTimeout };

// 读取一帧。先读 4 字节长度，再按长度分配 payload。
// 关键：长度超过 max_len 时立刻返回 kTooLarge，绝不先读入内存再拒绝；
// 整个帧（长度头+body）共享一个 deadline，防止 slowloris。
FrameStatus ReadFrame(int fd, std::uint32_t max_len, std::string& payload,
                      int timeout_ms) {
    if (timeout_ms <= 0) timeout_ms = 4500;
    const std::uint64_t deadline =
        NowMs() + static_cast<std::uint64_t>(timeout_ms);

    std::uint32_t be = 0;
    const IoStatus hs = ReadAllUntil(fd, &be, sizeof(be), deadline);
    if (hs == IoStatus::kTimeout) return FrameStatus::kTimeout;
    if (hs != IoStatus::kOk) return FrameStatus::kClosed;

    const std::uint32_t len = ntohl(be);
    if (len == 0 || len > max_len) return FrameStatus::kTooLarge;
    payload.resize(len);
    const IoStatus bs = ReadAllUntil(fd, payload.data(), len, deadline);
    if (bs == IoStatus::kTimeout) return FrameStatus::kTimeout;
    if (bs != IoStatus::kOk) return FrameStatus::kClosed;
    return FrameStatus::kOk;
}

bool WriteFrame(int fd, const std::string& payload, int timeout_ms) {
    if (timeout_ms <= 0) timeout_ms = 4500;
    const std::uint64_t deadline =
        NowMs() + static_cast<std::uint64_t>(timeout_ms);
    const std::uint32_t be = htonl(static_cast<std::uint32_t>(payload.size()));
    return WriteAllUntil(fd, &be, sizeof(be), deadline) == IoStatus::kOk &&
           WriteAllUntil(fd, payload.data(), payload.size(), deadline) == IoStatus::kOk;
}

// ---------------------------------------------------------------------------
// 协议
// ---------------------------------------------------------------------------

json ErrorResp(const json& id, const char* code, const std::string& msg) {
    return json{{"v", 1}, {"id", id}, {"ok", false}, {"code", code}, {"msg", msg}};
}

json OkResp(const json& id, json result) {
    return json{{"v", 1}, {"id", id}, {"ok", true}, {"result", std::move(result)}};
}

std::string Base64Encode(const unsigned char* data, std::size_t len) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((len + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 2 < len; i += 3) {
        const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16) |
                                (static_cast<std::uint32_t>(data[i + 1]) << 8) |
                                static_cast<std::uint32_t>(data[i + 2]);
        out.push_back(kTable[(v >> 18) & 0x3F]);
        out.push_back(kTable[(v >> 12) & 0x3F]);
        out.push_back(kTable[(v >> 6) & 0x3F]);
        out.push_back(kTable[v & 0x3F]);
    }
    if (i < len) {
        const bool two = (i + 1 < len);
        std::uint32_t v = static_cast<std::uint32_t>(data[i]) << 16;
        if (two) v |= static_cast<std::uint32_t>(data[i + 1]) << 8;
        out.push_back(kTable[(v >> 18) & 0x3F]);
        out.push_back(kTable[(v >> 12) & 0x3F]);
        out.push_back(two ? kTable[(v >> 6) & 0x3F] : '=');
        out.push_back('=');
    }
    return out;
}

struct Connection {
    explicit Connection(int f) : fd(f) {}
    ~Connection() {
        if (fd >= 0) ::close(fd);
    }
    int fd;
    int timeout_ms{ 4500 };  // 单帧读/写总预算，防止 slowloris / 慢读客户端
    std::mutex write_mu;     // 同一连接的多个 worker 响应串行写
};

// 每个连接一个 reader 线程。这里显式持有 thread，退出时可 shutdown + join，
// 避免 detached reader 在 state/queue 析构后继续访问（DESIGN_AUDIT A2）。
struct Reader {
    std::thread thread;
    std::atomic<bool> done{false};
    std::shared_ptr<Connection> conn;
};

std::mutex g_readers_mu;
std::vector<std::unique_ptr<Reader>> g_readers;

// 回收已经退出的 reader，避免连接频繁建立时线程对象无限增长。
void ReapReaders() {
    std::vector<std::unique_ptr<Reader>> finished;
    {
        std::lock_guard<std::mutex> lk(g_readers_mu);
        auto it = g_readers.begin();
        while (it != g_readers.end()) {
            if ((*it)->done.load()) {
                finished.push_back(std::move(*it));
                it = g_readers.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& r : finished) {
        if (r->thread.joinable()) r->thread.join();
    }
}

// 关闭所有活跃连接并 join reader。必须在销毁 state/queue 之前调用。
void ShutdownReaders() {
    std::vector<std::unique_ptr<Reader>> all;
    {
        std::lock_guard<std::mutex> lk(g_readers_mu);
        all.swap(g_readers);
    }
    for (auto& r : all) {
        if (r->conn && r->conn->fd >= 0) ::shutdown(r->conn->fd, SHUT_RDWR);
    }
    for (auto& r : all) {
        if (r->thread.joinable()) r->thread.join();
    }
}

struct Task {
    std::shared_ptr<Connection> conn;
    json request;                 // reader 已解析的信封，避免 worker 重复 parse
    std::size_t bytes = 0;        // 原始 payload 字节数，用于队列字节配额
    std::uint64_t deadline_ms = 0;  // 入队时计算；0 表示不超时
};

// 有界请求队列：同时限制“条数”和“总字节数”。
//
// Push 是非阻塞的：条数或字节超限都立刻返回 false，由 reader 回 OVERLOADED。
// 字节数按原始 payload 计（request 对象的堆开销另算，但同数量级）。
// Pop 时扣减字节数，保证长期运行不会漂移。
class TaskQueue {
public:
    TaskQueue(std::size_t cap, std::size_t max_bytes)
        : cap_(cap), max_bytes_(max_bytes) {}

    bool Push(Task task) {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopped_) return false;
        if (q_.size() >= cap_) return false;
        if (task.bytes > max_bytes_ - std::min(max_bytes_, queued_bytes_)) return false;
        queued_bytes_ += task.bytes;
        q_.push_back(std::move(task));
        cv_.notify_one();
        return true;
    }

    bool Pop(Task& task) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return stopped_ || !q_.empty(); });
        if (q_.empty()) return false;
        task = std::move(q_.front());
        q_.pop_front();
        queued_bytes_ -= std::min(queued_bytes_, task.bytes);
        return true;
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

    std::size_t depth() const {
        std::lock_guard<std::mutex> lock(mu_);
        return q_.size();
    }
    std::size_t queued_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return queued_bytes_;
    }

private:
    std::size_t cap_;
    std::size_t max_bytes_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Task> q_;
    std::size_t queued_bytes_ = 0;
    bool stopped_ = false;
};

// 请求门闸：保证 reload 的“无在途请求”语义，并让新请求在 reload 期间快速失败。
//
// 生命周期：
//   search/embed_batch: TryEnter → 处理 → Leave
//   reload:            BeginReload（置 reloading，等待 active==0）→ 加载/swap → EndReload
//   health:            不经过门闸
class RequestGate {
public:
    bool TryEnter() {
        std::lock_guard<std::mutex> lock(mu_);
        if (reloading_) return false;
        ++active_;
        return true;
    }
    void Leave() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (active_ > 0) --active_;
        }
        cv_.notify_all();
    }
    bool BeginReload(std::uint64_t deadline_ms) {
        std::unique_lock<std::mutex> lock(mu_);
        if (reloading_) return false;
        reloading_ = true;
        if (deadline_ms == 0) {
            cv_.wait(lock, [this] { return active_ == 0; });
        } else {
            cv_.wait_until(lock, std::chrono::steady_clock::time_point(
                                      std::chrono::milliseconds(deadline_ms)),
                           [this] { return active_ == 0; });
        }
        if (active_ != 0) {
            reloading_ = false;
            return false;
        }
        return true;
    }
    void EndReload() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            reloading_ = false;
        }
        cv_.notify_all();
    }
    int active() const {
        std::lock_guard<std::mutex> lock(mu_);
        return active_;
    }
    bool reloading() const {
        std::lock_guard<std::mutex> lock(mu_);
        return reloading_;
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    int active_ = 0;
    bool reloading_ = false;
};

class RequestGuard {
public:
    explicit RequestGuard(RequestGate& gate) : gate_(gate) {}
    ~RequestGuard() {
        if (entered_) gate_.Leave();
    }
    bool Enter() {
        entered_ = gate_.TryEnter();
        return entered_;
    }
    RequestGuard(const RequestGuard&) = delete;
    RequestGuard& operator=(const RequestGuard&) = delete;

private:
    RequestGate& gate_;
    bool entered_ = false;
};

class ReloadGuard {
public:
    explicit ReloadGuard(RequestGate& gate) : gate_(gate) {}
    ~ReloadGuard() {
        if (entered_) gate_.EndReload();
    }
    bool Begin(std::uint64_t deadline_ms) {
        entered_ = gate_.BeginReload(deadline_ms);
        return entered_;
    }
    ReloadGuard(const ReloadGuard&) = delete;
    ReloadGuard& operator=(const ReloadGuard&) = delete;

private:
    RequestGate& gate_;
    bool entered_ = false;
};

struct ServerState {
    std::mutex mu;                 // 保护 engine / artifact_dir
    std::mutex reload_mu;          // reload 串行化
    std::shared_ptr<RagEngine> engine;
    std::string artifact_dir;
    std::string artifact_root;     // 非空时从 CURRENT 解析 artifact_dir
    RagEngineConfig config;
    TaskQueue* queue = nullptr;         // search/embed_batch worker 队列
    TaskQueue* health_queue = nullptr;  // 独立 health 线程
    TaskQueue* control_queue = nullptr; // reload（单独线程，避免占 worker）
    RequestGate gate;
    int request_timeout_ms = 4500;
    std::size_t max_frame_bytes = 16u * 1024u * 1024u;
    float min_vector_score = 0.0f;      // 0.0 = 过滤 <=0；<0 关闭
    float min_bm25_score = 0.0f;
    bool verify_checksums = false;
    int max_connections = 8;
    int workers = 2;
};

std::shared_ptr<RagEngine> GetEngine(ServerState& st) {
    std::lock_guard<std::mutex> lock(st.mu);
    return st.engine;
}

// ---------------------------------------------------------------------------
// 配置：默认值 < JSON 文件 < 环境变量 < CLI
// ---------------------------------------------------------------------------

struct RagdConfig {
    std::string artifact;
    std::string artifact_root;   // 方案 A：从 <root>/CURRENT 解析实际 artifact 目录
    std::string endpoint = "uds:///tmp/bojirag.sock";
    std::string embed_model;
    std::string tokenizer;
    std::string expected_kb_version;

    int workers = 2;
    int max_connections = 8;
    int queue_capacity = 16;
    int intra_op = 1;
    int inter_op = 1;
    int embed_batch = 32;
    int sqlite_pool = 2;
    int sqlite_mmap_mb = 64;
    int queue_bytes_mb = 64;       // 队列总字节上限
    int max_frame_mb = 16;         // 单请求帧上限
    int request_timeout_ms = 4500; // 排队 + 处理总 deadline
    float min_vector_score = 0.0f; // 默认只过滤 <=0；生产按评测校准
    float min_bm25_score = 0.0f;
    bool verify_checksums = false;  // 启动/reload 时全量校验（默认只校验尺寸）
};

bool LoadRagdConfigFile(const std::string& path, RagdConfig& c, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "无法打开配置文件: " + path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    // 允许 UTF-8 BOM（Windows 编辑器常见）。
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
    json j;
    try {
        j = json::parse(text);
    } catch (const std::exception& e) {
        err = std::string("配置文件 JSON 解析失败: ") + e.what();
        return false;
    }
    if (!j.is_object()) {
        err = "配置文件必须是 JSON 对象";
        return false;
    }

    const auto get_str = [&](std::initializer_list<const char*> keys, std::string& dst) {
        for (const char* key : keys) {
            const auto it = j.find(key);
            if (it != j.end() && it->is_string()) {
                dst = it->get<std::string>();
                return;
            }
        }
    };
    const auto get_int = [&](std::initializer_list<const char*> keys, int& dst) {
        for (const char* key : keys) {
            const auto it = j.find(key);
            if (it != j.end() && it->is_number_integer()) {
                dst = it->get<int>();
                return;
            }
        }
    };
    const auto get_num = [&](std::initializer_list<const char*> keys, float& dst) {
        for (const char* key : keys) {
            const auto it = j.find(key);
            if (it != j.end() && it->is_number()) {
                dst = it->get<float>();
                return;
            }
        }
    };

    get_str({"artifact"}, c.artifact);
    get_str({"artifactRoot", "artifact_root"}, c.artifact_root);
    get_str({"endpoint"}, c.endpoint);
    get_str({"embedModel", "embed_model"}, c.embed_model);
    get_str({"tokenizer"}, c.tokenizer);
    get_str({"expectedKbVersion", "expected_kb_version"}, c.expected_kb_version);
    get_int({"workers"}, c.workers);
    get_int({"maxConnections", "max_connections"}, c.max_connections);
    get_int({"queueCapacity", "queue_capacity", "queue"}, c.queue_capacity);
    get_int({"intraOpThreads", "intra_op_threads"}, c.intra_op);
    get_int({"interOpThreads", "inter_op_threads"}, c.inter_op);
    get_int({"embedBatchSize", "embed_batch_size"}, c.embed_batch);
    get_int({"sqlitePoolSize", "sqlite_pool_size"}, c.sqlite_pool);
    get_int({"sqliteMmapMb", "sqlite_mmap_mb"}, c.sqlite_mmap_mb);
    get_int({"queueBytesMb", "queue_bytes_mb"}, c.queue_bytes_mb);
    get_int({"maxFrameMb", "max_frame_mb"}, c.max_frame_mb);
    get_int({"requestTimeoutMs", "request_timeout_ms"}, c.request_timeout_ms);
    get_num({"minVectorScore", "min_vector_score"}, c.min_vector_score);
    get_num({"minBm25Score", "min_bm25_score"}, c.min_bm25_score);
    if (const auto it = j.find("verifyChecksums"); it != j.end() && it->is_boolean()) {
        c.verify_checksums = it->get<bool>();
    } else if (const auto it2 = j.find("verify_checksums");
               it2 != j.end() && it2->is_boolean()) {
        c.verify_checksums = it2->get<bool>();
    }

    // 兼容嵌套写法：{"embed": {...}, "store": {...}}
    if (const auto e = j.find("embed"); e != j.end() && e->is_object()) {
        for (const auto& [k, v] : e->items()) {
            if (!v.is_number_integer()) continue;
            if (k == "intraOpThreads" || k == "intra_op_threads") c.intra_op = v.get<int>();
            else if (k == "interOpThreads" || k == "inter_op_threads") c.inter_op = v.get<int>();
            else if (k == "batchSize" || k == "batch_size") c.embed_batch = v.get<int>();
        }
    }
    if (const auto s = j.find("store"); s != j.end() && s->is_object()) {
        for (const auto& [k, v] : s->items()) {
            if (!v.is_number_integer()) continue;
            if (k == "sqlitePoolSize" || k == "sqlite_pool_size") c.sqlite_pool = v.get<int>();
            else if (k == "sqliteMmapMb" || k == "sqlite_mmap_mb") c.sqlite_mmap_mb = v.get<int>();
        }
    }
    return true;
}

void ApplyRagdEnv(RagdConfig& c) {
    const auto env_str = [](const char* name, std::string& dst) {
        if (const char* v = std::getenv(name)) dst = v;
    };
    const auto env_int = [](const char* name, int& dst) {
        if (const char* v = std::getenv(name)) {
            try {
                dst = std::stoi(v);
            } catch (...) {
            }
        }
    };
    const auto env_float = [](const char* name, float& dst) {
        if (const char* v = std::getenv(name)) {
            try {
                dst = std::stof(v);
            } catch (...) {
            }
        }
    };
    env_str("BOJI_RAG_ARTIFACT", c.artifact);
    env_str("BOJI_RAG_ARTIFACT_ROOT", c.artifact_root);
    env_str("BOJI_RAG_ENDPOINT", c.endpoint);
    env_str("BOJI_RAG_EMBED_MODEL", c.embed_model);
    env_str("BOJI_RAG_TOKENIZER", c.tokenizer);
    env_str("BOJI_RAG_EXPECTED_KB_VERSION", c.expected_kb_version);
    env_int("BOJI_RAG_WORKERS", c.workers);
    env_int("BOJI_RAG_MAX_CONNECTIONS", c.max_connections);
    env_int("BOJI_RAG_QUEUE", c.queue_capacity);
    env_int("BOJI_RAG_INTRA_OP", c.intra_op);
    env_int("BOJI_RAG_INTER_OP", c.inter_op);
    env_int("BOJI_RAG_EMBED_BATCH", c.embed_batch);
    env_int("BOJI_RAG_SQLITE_POOL", c.sqlite_pool);
    env_int("BOJI_RAG_SQLITE_MMAP_MB", c.sqlite_mmap_mb);
    env_int("BOJI_RAG_QUEUE_BYTES_MB", c.queue_bytes_mb);
    env_int("BOJI_RAG_MAX_FRAME_MB", c.max_frame_mb);
    env_int("BOJI_RAG_REQUEST_TIMEOUT_MS", c.request_timeout_ms);
    env_float("BOJI_RAG_MIN_VECTOR_SCORE", c.min_vector_score);
    env_float("BOJI_RAG_MIN_BM25_SCORE", c.min_bm25_score);
    if (const char* v = std::getenv("BOJI_RAG_VERIFY_CHECKSUMS")) c.verify_checksums = std::atoi(v) != 0;
}

int ClampInt(int v, int lo, int hi) { return std::max(lo, std::min(v, hi)); }

// health：给 /readyz、运维和缓存 key 使用。
//
// 返回的 kb_version/index_type/fts_ver 是 Server 判断“是否同一知识库”的依据。
// health 走独立 HealthLoop，不占用 worker，也不受 reload 门闸影响；
// 额外返回队列深度/字节、inflight、reload 状态，便于压测和排障。
json HandleHealth(const json& id, ServerState& st) {
    auto eng = GetEngine(st);
    if (!eng) return ErrorResp(id, "NOT_READY", "engine 未加载");
    const Manifest& m = eng->manifest();
    return OkResp(id, json{{"version", "0.1.0"},
                           {"kb_version", m.kb_version},
                           {"num_chunks", m.num_chunks},
                           {"num_docs", m.num_docs},
                           {"embedder", Sv(eng->embedder_name())},
                           {"dim", m.dim},
                           {"index_type", m.index_type},
                           {"fts_ver", m.fts_ver},
                           {"workers", st.workers},
                           {"max_connections", st.max_connections},
                           {"inflight", st.gate.active()},
                           {"reloading", st.gate.reloading()},
                           {"queue_depth", st.queue->depth()},
                           {"queue_bytes", st.queue->queued_bytes()},
                           {"max_frame_bytes", st.max_frame_bytes},
                           {"request_timeout_ms", st.request_timeout_ms}});
}

// search：协议参数 → QueryOptions → RagEngine::Query → JSON hit。
//
// 参数 clamp（服务端硬边界）：
//   top_k 1..100，candidates 1..1000；其余布尔/浮点直接透传。
// filters 是任意 key/value 对象；数字/布尔会转成字符串后与 chunk_meta 比较。
//
// 返回：{"kb_version": <当前引擎版本>, "hits": [...]}。
// text 为完整 chunk（可能 1KB 左右），snippet 为 ≤240 字摘要。
json HandleSearch(const json& id, const json& params, ServerState& st,
                  std::uint64_t deadline_ms) {
    const std::string query = params.value("query", std::string());
    if (query.empty()) return ErrorResp(id, "BAD_REQUEST", "query 不能为空");
    if (Utf8PrefixBytes(query, kMaxQueryChars) < query.size()) {
        return ErrorResp(id, "BAD_REQUEST", "query 过长（上限 4096 字符）");
    }

    // 与 reload 协调：reload 期间新请求直接 BUSY，避免在加载新引擎时混用两代引擎。
    RequestGuard guard(st.gate);
    if (!guard.Enter()) return ErrorResp(id, "BUSY", "reload 进行中，请稍后重试");

    QueryOptions opts;
    opts.top_k = std::max(1, std::min(params.value("top_k", 3), 100));
    opts.candidates = std::max(1, std::min(params.value("candidates", 20), 1000));
    opts.use_vector = params.value("use_vector", true);
    opts.use_bm25 = params.value("use_bm25", true);
    opts.rerank = params.value("rerank", false);
    opts.deduplicate = params.value("deduplicate", true);
    opts.rrf_k = params.value("rrf_k", 60.0f);
    opts.vector_weight =
        std::max(0.0f, std::min(params.value("vector_weight", 1.0f), 100.0f));
    opts.bm25_weight =
        std::max(0.0f, std::min(params.value("bm25_weight", 1.0f), 100.0f));
    opts.deadline_ms = deadline_ms;
    // 阈值默认由 ragd 配置提供；请求可以覆盖。默认 0.0 表示只过滤 <=0。
    opts.min_vector_score = params.value("min_vector_score", st.min_vector_score);
    opts.min_bm25_score = params.value("min_bm25_score", st.min_bm25_score);
    const bool include_text = params.value("include_text", true);

    // 通用 metadata 过滤：任意 key/value，RAG 不解释 key 的业务含义。
    // 值接受 string / number / bool（统一转成字符串）；缺失 key 视为不匹配。
    const auto filters = params.find("filters");
    if (filters != params.end()) {
        if (!filters->is_object()) return ErrorResp(id, "BAD_REQUEST", "filters 必须是对象");
        for (const auto& [key, value] : filters->items()) {
            if (key.empty()) return ErrorResp(id, "BAD_REQUEST", "filters 的 key 不能为空");
            std::string text;
            if (value.is_string()) {
                text = value.get<std::string>();
            } else if (value.is_number_unsigned()) {
                text = std::to_string(value.get<unsigned long long>());
            } else if (value.is_number_integer()) {
                text = std::to_string(value.get<long long>());
            } else if (value.is_number_float()) {
                text = value.dump();
            } else if (value.is_boolean()) {
                text = value.get<bool>() ? "true" : "false";
            } else {
                return ErrorResp(id, "BAD_REQUEST", "filters 的值必须是标量（string/number/bool）");
            }
            opts.filters[key] = std::move(text);
        }
    }

    auto eng = GetEngine(st);
    if (!eng) return ErrorResp(id, "NOT_READY", "engine 未加载");

    const QueryResult r = eng->Query(query, opts);
    if (r.stats.timed_out) return ErrorResp(id, "TIMEOUT", "检索超过请求超时时间");
    json hits = json::array();
    std::unordered_set<std::string> seen_chunks;
    for (const Hit& h : r.hits) {
        const std::string cid = ChunkIdString(h.chunk_id);
        // 服务端再次保证 chunk_id 唯一：即使 Retriever 未来引入 MMR/多通道，
        // 也不会让 Reactor 的预算被同一个 chunk 重复消耗。
        if (!seen_chunks.insert(cid).second) continue;

        // 先按 8192 字符上限截断 text，再从截断后的文本生成/校验 snippet，
        // 避免 snippet 引用 text 中已被裁掉的内容。
        std::string capped_text(h.text);
        bool text_truncated = false;
        if (Utf8PrefixBytes(capped_text, kMaxResponseTextChars) < capped_text.size()) {
            capped_text = std::string(
                              capped_text.substr(0, Utf8PrefixBytes(
                                                          capped_text, kMaxResponseTextChars - 1))) +
                          "…";
            text_truncated = true;
        }
        const std::string snippet = text_truncated
            ? MakeSnippet(capped_text, query, 240)
            : (h.snippet.empty() ? Snippet(capped_text) : h.snippet);
        // 协议契约：chunk_id 固定字符串；page/page_end 未知时为 null；
        // 其余字段类型固定（doc_id/score 数值，book/section 字符串，flags 布尔）。
        // book/section/source_path/metadata 是不可信文本：单行化、去控制字符、
        // 转义 "["，防止伪造 [TASK]/[GRADE_PLAN] 等 prompt 段落。
        json meta = json::object();
        std::unordered_set<std::string> used_keys;
        for (const auto& [key, value] : h.attributes) {
            std::string safe_key = SafePromptField(key, 128);
            if (!used_keys.insert(safe_key).second) {
                // 清洗后 key 碰撞（例如 "a\\nb" 与 "a b"）：加后缀保留两者。
                const std::string base = safe_key;
                int suffix = 2;
                do {
                    safe_key = base + "#" + std::to_string(suffix++);
                } while (!used_keys.insert(safe_key).second);
            }
            meta[safe_key] = SafePromptField(value, 1024);
        }
        json x{{"chunk_id", cid},
               {"doc_id", h.doc_id},
               {"book", SafePromptField(Sv(h.book), 256)},
               {"source_path", SafePromptField(Sv(h.source_path), 1024)},
               {"metadata", std::move(meta)},
               {"page", nullptr},
               {"page_end", nullptr},
               {"section", SafePromptField(Sv(h.section_path), 512)},
               {"score", h.score},
               {"vector_score", h.vector_score},
               {"bm25_score", h.bm25_score},
               {"is_exercise", h.is_exercise},
               {"is_answer", h.is_answer},
               {"is_example", h.is_example},
               {"snippet", snippet}};
        if (h.page > 0) x["page"] = h.page;
        if (h.page_end > 0) x["page_end"] = h.page_end;
        // 契约：`text` 是完整 chunk 原文（供组 prompt / 缓存），但服务端
        // 加硬上限，防止外部 AddChunks 注入超大文本；正常 256-token 块不受影响。
        if (include_text) x["text"] = std::move(capped_text);
        hits.push_back(std::move(x));
    }
    const bool zero_hit = hits.empty();
    json result{{"kb_version", eng->manifest().kb_version},
                {"hits", std::move(hits)},
                {"zero_hit", zero_hit},
                {"stats", json{{"best_vector_score", r.stats.best_vector_score},
                               {"best_bm25_score", r.stats.best_bm25_score},
                               {"vector_candidates", r.stats.vector_candidates},
                               {"bm25_candidates", r.stats.bm25_candidates},
                               {"threshold_filtered", r.stats.threshold_filtered},
                               {"timed_out", r.stats.timed_out},
                               {"bm25_error", r.stats.bm25_error},
                               {"attributes_error", r.stats.attributes_error}}}};
    if (zero_hit) {
        result["zero_reason"] =
            r.stats.threshold_filtered ? "THRESHOLD_FILTERED" : "NO_CANDIDATES";
    }
    return OkResp(id, std::move(result));
}

// embed_batch：离线建库/外部工具复用同一嵌入器。
//
// 只支持 encoding=base64（float32 小端、行主序、已 L2 归一化）；
// 单批最多 256 条，每条文本 ≤ kMaxEmbedTextChars，避免 tokenizer/ONNX
// 在超大输入上长时间占用 worker。
json HandleEmbedBatch(const json& id, const json& params, ServerState& st,
                      std::uint64_t deadline_ms) {
    const auto it = params.find("texts");
    if (it == params.end() || !it->is_array()) {
        return ErrorResp(id, "BAD_REQUEST", "texts 必须是字符串数组");
    }
    if (it->size() > kMaxEmbedBatch) {
        return ErrorResp(id, "BAD_REQUEST", "单批 texts 不能超过 256 条");
    }
    const std::string encoding = params.value("encoding", std::string("base64"));
    if (encoding != "base64") {
        return ErrorResp(id, "BAD_REQUEST", "暂只支持 encoding=base64");
    }

    std::vector<std::string> texts;
    texts.reserve(it->size());
    for (const auto& t : *it) {
        if (!t.is_string()) return ErrorResp(id, "BAD_REQUEST", "texts 元素必须是字符串");
        std::string text = t.get<std::string>();
        if (Utf8PrefixBytes(text, kMaxEmbedTextChars) < text.size()) {
            return ErrorResp(id, "BAD_REQUEST", "texts 单条超过 65536 字符上限");
        }
        texts.push_back(std::move(text));
    }
    std::vector<std::string_view> views;
    views.reserve(texts.size());
    for (const std::string& t : texts) views.emplace_back(t);

    RequestGuard guard(st.gate);
    if (!guard.Enter()) return ErrorResp(id, "BUSY", "reload 进行中，请稍后重试");
    if (DeadlineExpired(deadline_ms)) {
        return ErrorResp(id, "TIMEOUT", "embed_batch 排队超时");
    }

    auto eng = GetEngine(st);
    if (!eng) return ErrorResp(id, "NOT_READY", "engine 未加载");

    std::vector<float> values;
    eng->EmbedBatch(views, values);
    if (DeadlineExpired(deadline_ms)) {
        return ErrorResp(id, "TIMEOUT", "embed_batch 超过请求超时时间");
    }
    const int dim = eng->manifest().dim;
    if (dim <= 0 || values.size() != texts.size() * static_cast<std::size_t>(dim)) {
        return ErrorResp(id, "INTERNAL", "嵌入输出尺寸异常");
    }
    // 约定：float32 小端、行主序、已 L2 归一化。
    const std::string b64 = Base64Encode(
        reinterpret_cast<const unsigned char*>(values.data()), values.size() * sizeof(float));
    return OkResp(id, json{{"dim", dim}, {"encoding", "base64"}, {"values", b64}});
}

// reload：在请求线程内加载新 artifact，成功后原子换 shared_ptr。
//
// 测试阶段约束：
//   * 有 search/embed_batch 在途 → BUSY（但检查与请求开始之间存在竞态：
//     检查后仍可能有新请求进入旧引擎，旧引擎在 swap 后仍安全，只是不满足
//     “严格无在途”的运维语义）；
//   * 只允许同模型换目录：model_sha/tokenizer_sha 必须一致；换模型需停服；
//   * 新引擎会先完整加载（包括新的 ONNX Session），再比对指纹；
//     指纹不同会在加载后才拒绝，reload 失败时内存峰值仍然是 2× 引擎。
//
// 注意：reload 与 search 共用 worker 池，加载期间少一个 worker；大 artifact
// 的加载时间可能达到数秒到数十秒。
json HandleReload(const json& id, const json& params, ServerState& st,
                  std::uint64_t deadline_ms) {
    std::lock_guard<std::mutex> reload_lock(st.reload_mu);
    // 先关闭“新请求入口”，再等待在途请求归零；期间新 search/embed 直接 BUSY。
    ReloadGuard reload_guard(st.gate);
    if (!reload_guard.Begin(deadline_ms)) {
        return ErrorResp(id, "BUSY", "有检索/嵌入任务进行中，或等待超时");
    }
    std::string dir;
    std::string current_model;
    std::string current_tokenizer;
    std::string current_pooling;
    std::string current_query_prefix;
    std::string current_passage_prefix;
    int current_max_length = 0;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        dir = st.artifact_dir;
        if (st.engine) {
            const Manifest& m = st.engine->manifest();
            current_model = m.model_sha;
            current_tokenizer = m.tokenizer_sha;
            current_pooling = m.embed_pooling;
            current_query_prefix = m.embed_query_prefix;
            current_passage_prefix = m.embed_passage_prefix;
            current_max_length = m.embed_max_length;
        }
    }
    const std::string requested_dir = params.value("dir", std::string());
    if (!requested_dir.empty()) {
        dir = requested_dir;
        // 兼容：reload 参数指向“发布根”（含 CURRENT）时解析实际版本目录。
        std::error_code ec;
        if (fs::exists(fs::path(dir) / "CURRENT", ec)) {
            std::string resolve_err;
            if (!ResolveCurrentArtifact(dir, &dir, nullptr, &resolve_err)) {
                return ErrorResp(id, "INTERNAL", "解析 CURRENT 失败: " + resolve_err);
            }
        }
    } else if (!st.artifact_root.empty()) {
        std::string resolve_err;
        if (!ResolveCurrentArtifact(st.artifact_root, &dir, nullptr, &resolve_err)) {
            return ErrorResp(id, "INTERNAL", "解析 CURRENT 失败: " + resolve_err);
        }
    }
    const std::string expected = params.value("kb_version", std::string());

    // 测试阶段：只允许同模型换 artifact 目录；换模型需停服后重启。
    // 关键优化：先只读 manifest 比对 SHA，不创建 ONNX Session；不匹配直接拒绝。
    Manifest next_manifest;
    std::string err;
    if (st.verify_checksums && !VerifyArtifactChecksums(dir, &err)) {
        return ErrorResp(id, "INTERNAL", "制品校验失败: " + err);
    }
    if (!VectorStore::ReadManifest(dir, &next_manifest, &err)) {
        return ErrorResp(id, expected.empty() ? "INTERNAL" : "VERSION_MISMATCH", err);
    }
    // 同一模型文件也可能用不同 pooling/前缀/max_length 建库；这些参数
    // 会影响向量空间，只比较 model/tokenizer SHA 会允许不兼容制品切换。
    if (next_manifest.model_sha != current_model ||
        next_manifest.tokenizer_sha != current_tokenizer ||
        next_manifest.embed_pooling != current_pooling ||
        next_manifest.embed_query_prefix != current_query_prefix ||
        next_manifest.embed_passage_prefix != current_passage_prefix ||
        next_manifest.embed_max_length != current_max_length) {
        return ErrorResp(id, "BAD_REQUEST",
                         "测试阶段只允许同模型/同嵌入参数换 artifact 目录");
    }
    if (!expected.empty() && next_manifest.kb_version != expected) {
        return ErrorResp(id, "VERSION_MISMATCH", "kb_version 与请求不一致");
    }

    // 若 manifest 里的模型路径不可用，可显式给 embed_model/tokenizer。
    RagEngineConfig cfg;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        cfg = st.config;  // 保留启动时的线程/批大小/SQLite 参数
    }
    cfg.embed_model = params.value("embed_model", cfg.embed_model);
    cfg.embed_tokenizer = params.value("tokenizer", cfg.embed_tokenizer);
    cfg.expected_kb_version = expected;

    auto next = RagEngine::Open(dir, cfg, &err);
    if (!next) {
        return ErrorResp(id, expected.empty() ? "INTERNAL" : "VERSION_MISMATCH", err);
    }
    if (DeadlineExpired(deadline_ms)) {
        return ErrorResp(id, "TIMEOUT", "reload 超过请求超时时间，未切换");
    }
    const std::string kb = next->manifest().kb_version;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        st.engine = std::move(next);
        st.artifact_dir = dir;
        st.config = cfg;
    }
    return OkResp(id, json{{"kb_version", kb}});
}

json HandleRequest(const json& req, ServerState& st, std::uint64_t deadline_ms) {
    json id = req.contains("id") ? json(req["id"]) : json(0);
    if (!req.is_object()) return ErrorResp(id, "BAD_REQUEST", "请求必须是 JSON 对象");
    if (req.value("v", 1) != 1) {
        return ErrorResp(id, "VERSION_MISMATCH", "不支持的协议版本");
    }
    const std::string op = req.value("op", std::string());
    if (op.empty()) return ErrorResp(id, "BAD_REQUEST", "缺少 op");

    json params = req.value("params", json::object());
    if (!params.is_object()) return ErrorResp(id, "BAD_REQUEST", "params 必须是对象");

    if (op == "health") return HandleHealth(id, st);
    if (op == "search") return HandleSearch(id, params, st, deadline_ms);
    if (op == "embed_batch") return HandleEmbedBatch(id, params, st, deadline_ms);
    if (op == "reload") return HandleReload(id, params, st, deadline_ms);
    return ErrorResp(id, "NOT_FOUND", "未知 op: " + op);
}

// 请求 id（解析失败时用 0）。
json ReqId(const json& req) {
    return req.is_object() && req.contains("id") ? req["id"] : json(0);
}

// 统一响应出口：序列化异常兜底 + 同一连接写串行化。
// 返回 false 表示连接已不可写（调用方应 shutdown/退出）。
bool SendResponse(const std::shared_ptr<Connection>& conn, const json& resp) {
    std::string payload;
    try {
        payload = resp.dump();
    } catch (const std::exception& e) {
        payload = ErrorResp(0, "INTERNAL", std::string("响应序列化失败: ") + e.what()).dump();
    }
    std::lock_guard<std::mutex> lock(conn->write_mu);
    if (!WriteFrame(conn->fd, payload, conn->timeout_ms)) {
        ::shutdown(conn->fd, SHUT_RDWR);
        return false;
    }
    return true;
}

// 每个连接一个读取线程：分帧 → 解析信封 → 按 op 路由。
//
// 路由：
//   health      → health_queue（独立线程，不受 worker/reload 影响）
//   reload      → control_queue（独立线程，加载期间不占 worker）
//   search/embed/未知 op → worker queue（固定推理 worker 池）
//
// 为什么在这里解析 JSON：需要在入队前知道 op，并执行“队列字节配额”。
// 解析失败直接回 BAD_REQUEST，不进入队列。
void ReadLoop(std::shared_ptr<Connection> conn, ServerState* st) {
    try {
    while (!g_stop.load()) {
        std::string payload;
        const auto status = ReadFrame(conn->fd,
                                      static_cast<std::uint32_t>(std::min<std::size_t>(
                                          st->max_frame_bytes, 0xFFFFFFFFu)),
                                      payload, conn->timeout_ms);
        if (status == FrameStatus::kTooLarge) {
            // 不读取 payload；直接返回 BAD_REQUEST 并关闭连接。
            SendResponse(conn, ErrorResp(0, "BAD_REQUEST", "frame too large"));
            break;
        }
        if (status == FrameStatus::kTimeout) {
            // 慢速滴流/只发长度头：返回 TIMEOUT 后断开，释放 reader 和连接槽。
            SendResponse(conn, ErrorResp(0, "TIMEOUT", "frame read timeout"));
            break;
        }
        if (status != FrameStatus::kOk) break;

        json req;
        try {
            req = json::parse(payload);
        } catch (const std::exception& e) {
            SendResponse(conn, ErrorResp(0, "BAD_REQUEST",
                                         std::string("JSON 解析失败: ") + e.what()));
            continue;
        }

        const json id = ReqId(req);
        Task task;
        task.conn = conn;
        task.bytes = payload.size();
        task.deadline_ms = NowMs() + static_cast<std::uint64_t>(st->request_timeout_ms);
        task.request = std::move(req);

        std::string op;
        if (task.request.is_object()) {
            const auto it = task.request.find("op");
            if (it != task.request.end() && it->is_string()) op = it->get<std::string>();
        }
        TaskQueue* queue = st->queue;
        if (op == "health") queue = st->health_queue;
        else if (op == "reload") queue = st->control_queue;

        if (!queue->Push(std::move(task))) {
            if (!SendResponse(conn, ErrorResp(id, "OVERLOADED",
                                              "request queue full or byte limit exceeded"))) {
                break;
            }
        }
    }
    } catch (...) {
        // 保持 g_connections 计数平衡；连接由 shared_ptr 关闭。
    }
    g_connections.fetch_sub(1);
}

// 固定 worker 池：处理 search/embed_batch/未知 op。
//
// 取出任务后先检查 deadline：排队等待已经超时的请求直接回 TIMEOUT，
// 不再浪费一次 ONNX/FAISS 计算。
void WorkerLoop(ServerState* st) {
    while (!g_stop.load()) {
        Task task;
        if (!st->queue->Pop(task)) break;
        if (DeadlineExpired(task.deadline_ms)) {
            SendResponse(task.conn, ErrorResp(ReqId(task.request), "TIMEOUT", "请求排队超时"));
            continue;
        }
        json resp;
        try {
            resp = HandleRequest(task.request, *st, task.deadline_ms);
        } catch (const nlohmann::json::exception& e) {
            resp = ErrorResp(ReqId(task.request), "BAD_REQUEST",
                             std::string("参数类型错误: ") + e.what());
        } catch (const std::invalid_argument& e) {
            resp = ErrorResp(ReqId(task.request), "BAD_REQUEST", e.what());
        } catch (const std::out_of_range& e) {
            resp = ErrorResp(ReqId(task.request), "BAD_REQUEST", e.what());
        } catch (const std::exception& e) {
            // 引擎/DB/内存等内部错误不能伪装成客户端 BAD_REQUEST。
            resp = ErrorResp(ReqId(task.request), "INTERNAL",
                             std::string("处理失败: ") + e.what());
        } catch (...) {
            resp = ErrorResp(ReqId(task.request), "INTERNAL", "未知内部错误");
        }
        if (!SendResponse(task.conn, resp)) {
            // 连接已关闭；继续处理其他请求。
        }
    }
}

// health 独立线程：只处理 health，不参与 worker 队列，也不受 reload 门闸影响。
void HealthLoop(ServerState* st) {
    while (!g_stop.load()) {
        Task task;
        if (!st->health_queue->Pop(task)) break;
        if (DeadlineExpired(task.deadline_ms)) {
            // health 也遵守 deadline，避免 /readyz 长时间挂起。
            SendResponse(task.conn, ErrorResp(ReqId(task.request), "TIMEOUT", "health 排队超时"));
            continue;
        }
        json resp;
        try {
            resp = HandleRequest(task.request, *st, task.deadline_ms);
        } catch (const std::exception& e) {
            resp = ErrorResp(ReqId(task.request), "INTERNAL", e.what());
        }
        SendResponse(task.conn, resp);
    }
}

// reload 独立线程：加载新引擎可能耗时数秒，不能占用推理 worker。
void ControlLoop(ServerState* st) {
    while (!g_stop.load()) {
        Task task;
        if (!st->control_queue->Pop(task)) break;
        if (DeadlineExpired(task.deadline_ms)) {
            SendResponse(task.conn, ErrorResp(ReqId(task.request), "TIMEOUT", "reload 排队超时"));
            continue;
        }
        json resp;
        try {
            resp = HandleRequest(task.request, *st, task.deadline_ms);
        } catch (const nlohmann::json::exception& e) {
            resp = ErrorResp(ReqId(task.request), "BAD_REQUEST",
                             std::string("参数类型错误: ") + e.what());
        } catch (const std::invalid_argument& e) {
            resp = ErrorResp(ReqId(task.request), "BAD_REQUEST", e.what());
        } catch (const std::out_of_range& e) {
            resp = ErrorResp(ReqId(task.request), "BAD_REQUEST", e.what());
        } catch (const std::exception& e) {
            resp = ErrorResp(ReqId(task.request), "INTERNAL", e.what());
        } catch (...) {
            resp = ErrorResp(ReqId(task.request), "INTERNAL", "未知内部错误");
        }
        SendResponse(task.conn, resp);
    }
}

void Usage() {
    std::cerr
        << "用法: boji_ragd (--artifact <制品目录> | --artifact-root <发布根>) [选项]\n"
        << "  --config <ragd.json>                        配置文件（默认值 < JSON < 环境变量 < CLI）\n"
        << "  --artifact-root <目录>                      从 <目录>/CURRENT 读取当前版本\n"
        << "  --endpoint <uds:///path | tcp://host:port>  默认 uds:///tmp/bojirag.sock\n"
        << "  --embed-model <hash | onnx:模型路径>\n"
        << "  --tokenizer <sentencepiece.bpe.model>\n"
        << "  --expected-kb-version <sha256>              启动时强校验\n"
        << "  --workers <N>                               推理 worker 数（默认 2）\n"
        << "  --queue <N>                                 有界请求队列深度（默认 16）\n"
        << "  --max-connections <N>                       连接上限（默认 8）\n"
        << "  --intra-op <N>                              ONNX intra-op 线程数（默认 1）\n"
        << "  --inter-op <N>                              ONNX inter-op 线程数（默认 1）\n"
        << "  --embed-batch <N>                           运行期嵌入批大小（默认 32）\n"
        << "  --sqlite-pool <N>                           只读 SQLite 连接池（默认 2）\n"
        << "  --sqlite-mmap-mb <N>                        SQLite mmap 大小（默认 64）\n"
        << "  --queue-bytes-mb <N>                        队列总字节上限（默认 64MB）\n"
        << "  --max-frame-mb <N>                          单请求帧上限（默认 16MB）\n"
        << "  --request-timeout-ms <N>                    请求 deadline（默认 4500ms）\n"
        << "  --min-vector-score <F>                      向量阈值（默认 0.0，<0 关闭）\n"
        << "  --min-bm25-score <F>                        BM25 阈值（默认 0.0，<0 关闭）\n"
        << "  --verify-checksums                          启动/reload 时全量校验 checksums\n"
        << "环境变量: BOJI_RAG_CONFIG / BOJI_RAG_ARTIFACT / BOJI_RAG_ENDPOINT /\n"
        << "          BOJI_RAG_WORKERS / BOJI_RAG_MAX_CONNECTIONS / BOJI_RAG_QUEUE /\n"
        << "          BOJI_RAG_QUEUE_BYTES_MB / BOJI_RAG_MAX_FRAME_MB /\n"
        << "          BOJI_RAG_REQUEST_TIMEOUT_MS / BOJI_RAG_MIN_VECTOR_SCORE /\n"
        << "          BOJI_RAG_MIN_BM25_SCORE / BOJI_RAG_VERIFY_CHECKSUMS /\n"
        << "          BOJI_RAG_INTRA_OP / BOJI_RAG_INTER_OP / BOJI_RAG_EMBED_BATCH /\n"
        << "          BOJI_RAG_SQLITE_POOL / BOJI_RAG_SQLITE_MMAP_MB\n";
}

}  // namespace

int main(int argc, char** argv) {
    RagdConfig rc;
    std::string config_path;
    if (const char* v = std::getenv("BOJI_RAG_CONFIG")) config_path = v;

    // 第一遍：只找 --config / --help；先加载 JSON 与环境变量，再用 CLI 覆盖。
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            Usage();
            return 0;
        }
        if (a == "--config" && i + 1 < argc) config_path = argv[++i];
    }
    if (!config_path.empty()) {
        std::string cfg_err;
        if (!LoadRagdConfigFile(config_path, rc, cfg_err)) {
            std::cerr << cfg_err << "\n";
            return 2;
        }
    }
    ApplyRagdEnv(rc);

    // 第二遍：CLI 覆盖。
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next_str = [&](std::string& dst) {
            if (i + 1 < argc) {
                dst = argv[++i];
                return true;
            }
            return false;
        };
        const auto next_int = [&](int& dst) {
            if (i + 1 < argc) {
                try {
                    dst = std::stoi(argv[++i]);
                    return true;
                } catch (...) {
                    return false;
                }
            }
            return false;
        };
        const auto next_float = [&](float& dst) {
            if (i + 1 < argc) {
                try {
                    dst = std::stof(argv[++i]);
                    return true;
                } catch (...) {
                    return false;
                }
            }
            return false;
        };
        if (a == "--config") {
            if (i + 1 >= argc) { Usage(); return 2; }
            ++i;
        } else if (a == "--artifact") {
            if (!next_str(rc.artifact)) { Usage(); return 2; }
            rc.artifact_root.clear();  // CLI 显式指定直接目录时覆盖配置里的 root
        } else if (a == "--artifact-root") {
            if (!next_str(rc.artifact_root)) { Usage(); return 2; }
            rc.artifact.clear();       // CLI 显式指定 root 时覆盖配置里的直接目录
        } else if (a == "--endpoint") {
            if (!next_str(rc.endpoint)) { Usage(); return 2; }
        } else if (a == "--embed-model") {
            if (!next_str(rc.embed_model)) { Usage(); return 2; }
        } else if (a == "--tokenizer") {
            if (!next_str(rc.tokenizer)) { Usage(); return 2; }
        } else if (a == "--expected-kb-version") {
            if (!next_str(rc.expected_kb_version)) { Usage(); return 2; }
        } else if (a == "--workers") {
            if (!next_int(rc.workers)) { Usage(); return 2; }
        } else if (a == "--queue") {
            if (!next_int(rc.queue_capacity)) { Usage(); return 2; }
        } else if (a == "--max-connections") {
            if (!next_int(rc.max_connections)) { Usage(); return 2; }
        } else if (a == "--intra-op") {
            if (!next_int(rc.intra_op)) { Usage(); return 2; }
        } else if (a == "--inter-op") {
            if (!next_int(rc.inter_op)) { Usage(); return 2; }
        } else if (a == "--embed-batch") {
            if (!next_int(rc.embed_batch)) { Usage(); return 2; }
        } else if (a == "--sqlite-pool") {
            if (!next_int(rc.sqlite_pool)) { Usage(); return 2; }
        } else if (a == "--sqlite-mmap-mb") {
            if (!next_int(rc.sqlite_mmap_mb)) { Usage(); return 2; }
        } else if (a == "--queue-bytes-mb") {
            if (!next_int(rc.queue_bytes_mb)) { Usage(); return 2; }
        } else if (a == "--max-frame-mb") {
            if (!next_int(rc.max_frame_mb)) { Usage(); return 2; }
        } else if (a == "--request-timeout-ms") {
            if (!next_int(rc.request_timeout_ms)) { Usage(); return 2; }
        } else if (a == "--min-vector-score") {
            if (!next_float(rc.min_vector_score)) { Usage(); return 2; }
        } else if (a == "--min-bm25-score") {
            if (!next_float(rc.min_bm25_score)) { Usage(); return 2; }
        } else if (a == "--verify-checksums") {
            rc.verify_checksums = true;
        } else if (a == "-h" || a == "--help") {
            Usage();
            return 0;
        } else {
            std::cerr << "未知参数: " << a << "\n";
            Usage();
            return 2;
        }
    }

    // 防御性 clamp；允许按部署环境灵活调整。
    rc.workers = ClampInt(rc.workers, 1, 32);
    rc.max_connections = ClampInt(rc.max_connections, 1, 64);
    rc.queue_capacity = ClampInt(rc.queue_capacity, 1, 4096);
    rc.intra_op = ClampInt(rc.intra_op, 0, 32);
    rc.inter_op = ClampInt(rc.inter_op, 0, 32);
    rc.embed_batch = ClampInt(rc.embed_batch, 1, 256);
    rc.sqlite_pool = ClampInt(rc.sqlite_pool, 1, 64);
    rc.sqlite_mmap_mb = ClampInt(rc.sqlite_mmap_mb, 8, 1024);
    rc.queue_bytes_mb = ClampInt(rc.queue_bytes_mb, 1, 4096);
    rc.max_frame_mb = ClampInt(rc.max_frame_mb, 1, 64);
    rc.request_timeout_ms = ClampInt(rc.request_timeout_ms, 100, 60000);
    rc.min_vector_score = std::max(-1.0f, std::min(rc.min_vector_score, 1.0f));
    rc.min_bm25_score = std::max(-1.0f, std::min(rc.min_bm25_score, 100000.0f));

    if (rc.artifact.empty() && rc.artifact_root.empty()) {
        Usage();
        return 2;
    }
    // 兼容：--artifact 指向“发布根”（含 CURRENT）时自动按版本布局解析。
    if (rc.artifact_root.empty() && !rc.artifact.empty()) {
        std::error_code ec;
        if (fs::exists(fs::path(rc.artifact) / "CURRENT", ec)) {
            rc.artifact_root = rc.artifact;
            rc.artifact.clear();
        }
    }
    if (rc.endpoint.empty()) rc.endpoint = "uds:///tmp/bojirag.sock";

    RagEngineConfig cfg;
    cfg.embed_model = rc.embed_model;
    cfg.embed_tokenizer = rc.tokenizer;
    cfg.expected_kb_version = rc.expected_kb_version;
    cfg.embed_intra_op_threads = rc.intra_op;
    cfg.embed_inter_op_threads = rc.inter_op;
    cfg.embed_batch_size = rc.embed_batch;
    cfg.store_sqlite_pool_size = rc.sqlite_pool;
    cfg.store_sqlite_mmap_mb = rc.sqlite_mmap_mb;

    std::string err;
    std::string artifact_dir = rc.artifact;
    if (!rc.artifact_root.empty()) {
        if (!ResolveCurrentArtifact(rc.artifact_root, &artifact_dir, nullptr, &err)) {
            std::cerr << "解析 CURRENT 失败: " << err << "\n";
            return 1;
        }
    }
    if (rc.verify_checksums && !VerifyArtifactChecksums(artifact_dir, &err)) {
        std::cerr << "制品校验失败: " << err << "\n";
        return 1;
    }
    auto engine = RagEngine::Open(artifact_dir, cfg, &err);
    if (!engine) {
        std::cerr << "加载制品失败: " << err << "\n";
        return 1;
    }

    // 先创建监听 socket，再启动线程：如果端口/UDS 绑定失败，直接退出，
    // 不会留下 joinable 的 worker/health/control 线程（否则 std::thread 析构会 terminate）。
    Endpoint ep;
    if (!ParseEndpoint(rc.endpoint, ep, err)) {
        std::cerr << err << "\n";
        return 1;
    }
    const int listener =
        ep.is_unix ? ListenUnix(ep.path, err) : ListenTcp(ep.host, ep.port, err);
    if (listener < 0) {
        std::cerr << err << "\n";
        return 1;
    }

    // state/queue 可以是栈对象：退出时先 g_stop、stop 队列、shutdown+join
    // 所有 reader，再 join worker/health/control，最后才析构它们。
    ServerState state;
    state.engine = std::move(engine);
    state.artifact_dir = artifact_dir;
    state.artifact_root = rc.artifact_root;
    state.config = cfg;
    state.request_timeout_ms = rc.request_timeout_ms;
    state.max_frame_bytes =
        static_cast<std::size_t>(rc.max_frame_mb) * 1024u * 1024u;
    state.min_vector_score = rc.min_vector_score;
    state.min_bm25_score = rc.min_bm25_score;
    state.verify_checksums = rc.verify_checksums;
    state.max_connections = rc.max_connections;
    state.workers = rc.workers;

    const std::size_t queue_max_bytes =
        static_cast<std::size_t>(rc.queue_bytes_mb) * 1024u * 1024u;
    TaskQueue queue(static_cast<std::size_t>(rc.queue_capacity), queue_max_bytes);
    TaskQueue health_queue(8, 1u * 1024u * 1024u);
    TaskQueue control_queue(4, 4u * 1024u * 1024u);
    state.queue = &queue;
    state.health_queue = &health_queue;
    state.control_queue = &control_queue;

    std::vector<std::thread> worker_threads;
    worker_threads.reserve(static_cast<std::size_t>(rc.workers));
    for (int i = 0; i < rc.workers; ++i) {
        worker_threads.emplace_back(WorkerLoop, &state);
    }
    std::thread health_thread(HealthLoop, &state);
    std::thread control_thread(ControlLoop, &state);

    ::signal(SIGINT, OnSignal);
    ::signal(SIGTERM, OnSignal);
    ::signal(SIGPIPE, SIG_IGN);

    std::cout << "boji_ragd listening on " << rc.endpoint
              << "  kb_version=" << state.engine->manifest().kb_version
              << "  chunks=" << state.engine->manifest().num_chunks
              << "  workers=" << rc.workers << "  queue=" << rc.queue_capacity
              << "  queue_bytes=" << queue_max_bytes
              << "  max_frame=" << state.max_frame_bytes
              << "  timeout_ms=" << rc.request_timeout_ms
              << "  max_connections=" << rc.max_connections << "\n";

    while (!g_stop.load()) {
        pollfd p{listener, POLLIN, 0};
        const int poll_rc = ::poll(&p, 1, 500);
        if (poll_rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (poll_rc == 0) continue;
        const int client = ::accept(listener, nullptr, nullptr);
        if (client < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (g_connections.fetch_add(1) >= rc.max_connections) {
            g_connections.fetch_sub(1);
            ::close(client);
            continue;
        }
        ReapReaders();
        auto conn = std::make_shared<Connection>(client);
        // 帧读/写独立于后续处理 deadline；给大 embed_batch 留 10s 余量。
        conn->timeout_ms = std::max(state.request_timeout_ms, 10000);
        auto reader = std::make_unique<Reader>();
        reader->conn = conn;
        Reader* raw = reader.get();
        {
            std::lock_guard<std::mutex> lk(g_readers_mu);
            g_readers.push_back(std::move(reader));
        }
        try {
            raw->thread = std::thread([raw, &state] {
                ReadLoop(raw->conn, &state);
                raw->done.store(true);
            });
        } catch (...) {
            std::unique_ptr<Reader> failed;
            {
                std::lock_guard<std::mutex> lk(g_readers_mu);
                auto it = std::find_if(g_readers.begin(), g_readers.end(),
                                       [raw](const auto& p) { return p.get() == raw; });
                if (it != g_readers.end()) {
                    failed = std::move(*it);
                    g_readers.erase(it);
                }
            }
            g_connections.fetch_sub(1);
        }
    }

    // 先唤醒所有阻塞在 recv 的 reader，再 join，最后才销毁 state/queue。
    g_stop.store(true);
    queue.Stop();
    health_queue.Stop();
    control_queue.Stop();
    ShutdownReaders();
    for (std::thread& t : worker_threads) {
        if (t.joinable()) t.join();
    }
    if (health_thread.joinable()) health_thread.join();
    if (control_thread.joinable()) control_thread.join();
    ::close(listener);
    if (ep.is_unix) ::unlink(ep.path.c_str());
    return 0;
}
