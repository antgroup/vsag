# VSAG Go 接口

[English](README.md)

支持 Linux amd64，需要 Go 1.22 及以上、cgo、C/C++ 编译器、CMake 和 [VSAG 的 Ubuntu 构建依赖](../scripts/deps/install_deps_ubuntu.sh)。单独安装 Go 模块无法提供原生头文件和动态库。在路径不含空格的 VSAG 仓库根目录运行以下命令。

```sh
sudo apt-get install gfortran libopenblas-dev liblapacke-dev
bash go_bindings/check.sh
```

脚本通过 ENABLE_PYBINDS 构建已有的 vsag_c 目标，不需要 Python 运行时。随后执行静态检查、常规测试、竞态检测、严格 cgo 检查、AddressSanitizer 和[完整示例](example/main.go)。在新终端复用构建结果时运行以下命令。

```sh
export CGO_ENABLED=1
export CGO_LDFLAGS="-L$PWD/build-go/src"
export LD_LIBRARY_PATH="$PWD/build-go/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd go_bindings
go run ./example
go test -run '^$' -bench BenchmarkSearch -benchmem -count 3
```

其他 Go 项目可通过 go.mod 的 replace 指向本地 github.com/antgroup/vsag/go_bindings 模块。若使用已安装的 SDK，通过 CGO_CFLAGS 指定匹配的头文件目录，并将链接和加载路径指向 libvsag_c.so 所在目录。

## 使用约定

Linux amd64 工作流使用 Go 1.26.x 完成全套检查，并用 Go 1.22.12 复用相同的原生库运行功能测试。

KNN 和 BatchKNN 每次调用默认最多为 Go 结果缓冲区分配 64 MiB。amd64 下按行数 ×（64 + 12 × k）字节估算，包含结果行、计数、编号和距离。超限会在分配结果前返回错误，用 `errors.Is(err, vsag.ErrResultTooLarge)` 判断。可减小 k、拆分批次，或调用 `index.SetResultLimit(16 << 20)` 将上限设为 16 MiB。上限必须为正，同一索引的副本共享设置。Load 创建的索引恢复默认上限。该限制不涵盖输入、过滤器、分配器开销、并发请求和原生库内存。

- 原生 FP32 单行字节数必须能用 32 位无符号整数表示。Go 接口将 L2/IP 的 `dim` 上限设为 1,073,741,823，余弦距离为可选的向量范数预留一个浮点数，上限为 1,073,741,822。实际容量取决于后端和可用内存。
- New 和 Load 只支持 `hgraph`、`ivf` 和 `brute_force`。可省略 `repr` 或设为 `dense`。dim 必须为正，dtype 为 float32。向量按行连续排列，每行对应一个 int64 ID。Build 和 Add 需要同时检查错误及后端拒绝的 ID。
- New 和 Load 的配置都必须包含小写的 `metric_type`。`extra_info_size` 默认为 0。若大于 0，每行都需要附加数据，当前 Build 和 Add 无法提供，因此会在调用底层库前返回 `ErrUnsupported`。仍可加载和查询兼容的快照。
- KNN 接收一行向量。BatchKNN 一次跨语言调用处理多行，原生端依次查询。nil 表示不过滤，可指定非空 ID 允许名单、拒绝名单或闭区间。IVF 路由的 Count 可能大于 k，切片仅包含前 k 个结果。
- 首次调用 New 或 Load 时会核对动态库与编译时头文件的 C API 版本，每个进程只检查一次。如果 `errors.Is(err, vsag.ErrABI)` 为真，请检查动态库搜索路径。
- New 和 Load 仅支持内存存储。两者都会在创建底层对象前拒绝含后备文件路径或非内存存储方式的配置，返回 `ErrUnsupported`，避免 Save 截断索引正在使用的存储文件。Save 仍会覆盖指定目标，请使用专用的快照路径。Load 需要原索引名和配置。
- HGraph 和 BruteForce 没有附加数据时仍按向量 ID 过滤。只有当 `extra_info_size` 大于 0 时，ID 过滤器与 `use_extra_info_filter: true` 同时使用才会返回 `ErrUnsupported`。
- IVF 开启 `disable_bucket_scan: true` 时只返回分桶编号，底层不会执行向量过滤。此时请传入 nil 过滤器，否则接口返回 `ErrUnsupported`。必填参数 `ivf.scan_buckets_count` 由底层 IVF 搜索校验。
- Load 要求 Linux 的 `/proc/self/fd` 可用，且文件尾部可读。更新快照时应先写入另一个文件，再用原子重命名替换原路径。即使路径被替换，检查和加载仍使用同一个已打开的文件。加载时不要原地覆写快照。打开失败时返回 Go 文件错误，检查失败时停止加载并保留底层错误。
- 仅加载可信、内容不变且非空的普通文件。检查器必须报告元数据完整，且索引名称、向量维度、距离算法、数据类型和额外信息大小（包括零值）均与配置匹配。元数据不完整或不匹配时，Load 会在反序列化前返回 `ErrInvalid`。缺少这些字段的旧快照需使用原始数据重建。这些检查无法验证全部二进制内容。
- Remove 在内存中标记删除。实际删除了数据，或底层删除报错且无法排除部分修改时，Save 会返回 `ErrUnsupported`，不会打开目标文件。传入空列表或成功删除零条记录不会改变保存状态。旧快照仍包含原数据。要持久化删除结果，请用保留的数据新建索引并保存。
- 增删、过滤和持久化能力取决于索引类型。可用 errors.Is 检查 ErrUnsupported，或用 errors.As 读取原生错误码。
- 创建后立即安排 defer index.Close()。查询可并发，写入、保存和关闭互斥。Close 等待在途调用，重复关闭安全，关闭后操作返回 ErrClosed。
- 原生数据集在同一次 cgo 调用内销毁。调用期间不得修改输入。结果由 Go 持有，关闭后仍有效。单独保留一行会使该批次的底层数组继续存活。

## 验证

测试通过 C 与 Go 加载相同的 HGraph、IVF 和 BruteForce 文件，对固定种子的查询逐项比较数量、ID 和 FP32 距离。基准采用 1024 条 32 维向量，L2 距离，k 为 5，每批 1 或 32 条。相同批量下比较每次调用耗时和每秒查询数。原生循环复用输出缓冲区，Go 耗时包含校验、锁、跨语言调用和结果分配。额外开销为（Go 耗时 / C 耗时 − 1）× 100%。

竞态检测覆盖 Go 同步逻辑。默认 ASan 检查覆盖 Go 和 cgo 构建部分，独立编译的原生库内部需另行插桩验证。

脚本先用默认根扫描运行独立 C 客户端的泄漏检测。在 WSL 上，扫描 Go 注册的堆区域可能导致 LeakSanitizer 崩溃，因此仅 Go 测试默认使用 `LSAN_OPTIONS=use_root_regions=0`，保留泄漏检测并将这些区域排除在可达性根集合之外。其他主机可设置 `LSAN_OPTIONS=use_root_regions=1` 复核默认扫描行为。
