// Package vsag provides dense float32 vector search through the native VSAG C ABI.
package vsag

/*
#cgo CFLAGS: -I${SRCDIR}/../include
#cgo LDFLAGS: -lvsag_c
#include <stdlib.h>
#include <vsag/vsag_c_api.h>

// Keep the entire dataset lifetime inside one cgo call. The numeric slices
// remain pinned by cgo until the last borrowing handle has been destroyed.
static vsag_error_t* write_rows(vsag_index_t* index, int build, int64_t n,
    int64_t dim, const int64_t* ids, const float* rows, vsag_id_list_t** rejected) {
    vsag_dataset_t* data = NULL;
    vsag_error_t* err = vsag_dataset_create(&data);
    if (!err) err = vsag_dataset_set_num_elements(data, n);
    if (!err) err = vsag_dataset_set_dim(data, dim);
    if (!err) err = vsag_dataset_set_ids(data, ids);
    if (!err) err = vsag_dataset_set_float32_vectors(data, rows);
    if (!err) {
        err = build ? vsag_index_build_with_failed_ids(index, data, rejected)
                    : vsag_index_add_with_failed_ids(index, data, rejected);
    }
    vsag_dataset_destroy(data);
    return err;
}
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"syscall"
	"unsafe"
)

var (
	ErrABI            = errors.New("vsag: C API version mismatch")
	ErrClosed         = errors.New("vsag: closed index")
	ErrInvalid        = errors.New("vsag: invalid input")
	ErrResultTooLarge = errors.New("vsag: query result exceeds byte limit")
	ErrUnsupported    = errors.New("vsag: unsupported index or operation")
)

// NativeError preserves the native error code after releasing the C error.
type NativeError struct {
	Code    int
	Message string
}

func (e *NativeError) Error() string { return fmt.Sprintf("vsag (%d): %s", e.Code, e.Message) }
func (e *NativeError) Is(target error) bool {
	return target == ErrUnsupported && (e.Code == C.VSAG_UNSUPPORTED_INDEX || e.Code == C.VSAG_UNSUPPORTED_INDEX_OPERATION)
}
func check(e *C.vsag_error_t) error {
	if e == nil {
		return nil
	}
	defer C.vsag_error_destroy(e)
	return &NativeError{int(C.vsag_error_code(e)), C.GoString(C.vsag_error_message(e))}
}

// Index copies share the same lifetime. Always call Close when finished.
type Index struct{ state *handle }
type handle struct {
	sync.RWMutex
	ptr         *C.vsag_index_t
	backend     string
	dim         int
	extraSize   int
	resultLimit int
	saveBlocked bool
}

var checkABI = sync.OnceValue(func() error {
	return validateABI(uint32(C.vsag_c_api_version()), C.VSAG_C_API_VERSION)
})

func validateABI(library, header uint32) error {
	if library != header {
		return fmt.Errorf("%w: libvsag_c reports %d, header expects %d", ErrABI, library, header)
	}
	return nil
}

// Match native keys exactly. The metric is required but extra_info_size defaults to zero.
func metricAndExtra(fields map[string]json.RawMessage) (string, int, error) {
	var metric string
	if raw, ok := fields["metric_type"]; !ok {
		return "", 0, fmt.Errorf("%w: missing metric_type", ErrInvalid)
	} else if err := json.Unmarshal(raw, &metric); err != nil {
		return "", 0, fmt.Errorf("%w: reading metric_type: %w", ErrInvalid, err)
	}
	if metric == "" {
		return "", 0, fmt.Errorf("%w: empty metric_type", ErrInvalid)
	}
	var extra int
	if raw, ok := fields["extra_info_size"]; ok {
		if err := json.Unmarshal(raw, &extra); err != nil {
			return "", 0, fmt.Errorf("%w: reading extra_info_size: %w", ErrInvalid, err)
		}
		if extra < 0 || string(raw) == "null" {
			return "", 0, fmt.Errorf("%w: expected nonnegative extra_info_size", ErrInvalid)
		}
	}
	return metric, extra, nil
}

func validateDimension(dim int, metric string) error {
	// FlattenInterface stores row bytes in uint32. This bound also fits
	// FP32Quantizer's signed int dimension, without multiplying user input.
	limit := math.MaxUint32 / 4
	if metric == "cosine" {
		limit-- // Reserve one float32 for the optional stored norm.
	}
	if dim <= 0 || dim > limit {
		return fmt.Errorf("%w: dim must be between 1 and %d for %s", ErrInvalid, limit, metric)
	}
	return nil
}

// New creates an in-memory dense float32 hgraph, ivf or brute_force index.
func New(name, config string) (*Index, error) {
	if name == "" || strings.ContainsRune(name, 0) {
		return nil, ErrInvalid
	}
	switch name {
	case "hgraph", "ivf", "brute_force":
	default:
		return nil, fmt.Errorf("%w: dense backend %q", ErrUnsupported, name)
	}
	if err := checkABI(); err != nil {
		return nil, err
	}
	var fields map[string]json.RawMessage
	var dim int
	var dtype string
	if json.Unmarshal([]byte(config), &fields) != nil ||
		json.Unmarshal(fields["dim"], &dim) != nil ||
		json.Unmarshal(fields["dtype"], &dtype) != nil || dtype != "float32" {
		return nil, fmt.Errorf("%w: expected positive dim and float32 dtype", ErrInvalid)
	}
	var repr string
	if raw, ok := fields["repr"]; ok && (json.Unmarshal(raw, &repr) != nil || repr != "dense") {
		return nil, fmt.Errorf("%w: expected dense repr", ErrUnsupported)
	}
	metric, extra, err := metricAndExtra(fields)
	if err != nil {
		return nil, err
	}
	if err := validateDimension(dim, metric); err != nil {
		return nil, err
	}
	// Construction may resize backing files, and Save cannot safely detect
	// every alias of a live mapping. Reject file storage before either can run.
	var params any
	if err := json.Unmarshal([]byte(config), &params); err != nil {
		return nil, fmt.Errorf("%w: reading storage configuration: %w", ErrInvalid, err)
	}
	if !memoryOnly(params) {
		return nil, fmt.Errorf("%w: Go indexes require in-memory storage", ErrUnsupported)
	}
	cn, cc := C.CString(name), C.CString(config)
	defer C.free(unsafe.Pointer(cn))
	defer C.free(unsafe.Pointer(cc))
	var p *C.vsag_index_t
	if err := check(C.vsag_index_create(cn, cc, &p)); err != nil {
		return nil, err
	}
	return &Index{&handle{ptr: p, backend: name, dim: dim, extraSize: extra, resultLimit: DefaultResultLimit}}, nil
}

// Close waits for in-flight calls. Repeated calls are safe.
func (i *Index) Close() error {
	if i == nil || i.state == nil {
		return nil
	}
	h := i.state
	h.Lock()
	defer h.Unlock()
	if h.ptr != nil {
		C.vsag_index_destroy(h.ptr)
		h.ptr = nil
	}
	return nil
}

func (i *Index) acquire(read bool) (*handle, func(), error) {
	if i == nil || i.state == nil {
		return nil, nil, ErrClosed
	}
	h := i.state
	unlock := h.Unlock
	if read {
		h.RLock()
		unlock = h.RUnlock
	} else {
		h.Lock()
	}
	if h.ptr == nil {
		unlock()
		return nil, nil, ErrClosed
	}
	return h, unlock, nil
}

func idPtr(ids []int64) *C.int64_t     { return (*C.int64_t)(unsafe.Pointer(unsafe.SliceData(ids))) }
func floatPtr(rows []float32) *C.float { return (*C.float)(unsafe.Pointer(unsafe.SliceData(rows))) }

// Build indexes row-major vectors and returns IDs rejected by the backend.
func (i *Index) Build(ids []int64, rows []float32) ([]int64, error) { return i.write(ids, rows, 1) }

// Add inserts rows and returns IDs rejected by the backend.
func (i *Index) Add(ids []int64, rows []float32) ([]int64, error) { return i.write(ids, rows, 0) }

func (i *Index) write(ids []int64, rows []float32, build C.int) ([]int64, error) {
	h, done, err := i.acquire(false)
	if err != nil {
		return nil, err
	}
	defer done()
	// write_rows supplies only IDs and vectors, never a per-row payload.
	if h.extraSize > 0 {
		return nil, fmt.Errorf("%w: Build and Add cannot supply extra_info_size=%d", ErrUnsupported, h.extraSize)
	}
	if len(ids) == 0 || len(rows)%h.dim != 0 || len(rows)/h.dim != len(ids) {
		return nil, fmt.Errorf("%w: vector and ID lengths do not match dimension %d", ErrInvalid, h.dim)
	}
	var rejected *C.vsag_id_list_t
	if err := check(C.write_rows(
		h.ptr, build, C.int64_t(len(ids)), C.int64_t(h.dim),
		idPtr(ids), floatPtr(rows), &rejected,
	)); err != nil {
		return nil, err
	}
	defer C.vsag_id_list_destroy(rejected)
	data := unsafe.Slice((*int64)(unsafe.Pointer(C.vsag_id_list_data(rejected))), int(C.vsag_id_list_count(rejected)))
	return append([]int64(nil), data...), nil
}

// Remove marks IDs in memory. A positive count or a native removal error
// disables Save on this index and all copies of it.
func (i *Index) Remove(ids []int64) (int, error) {
	h, done, err := i.acquire(false)
	if err != nil {
		return 0, err
	}
	defer done()
	if len(ids) == 0 {
		return 0, ErrInvalid
	}
	var n C.uint64_t
	err = check(C.vsag_index_remove(h.ptr, idPtr(ids), C.uint64_t(len(ids)), &n))
	// Snapshots can omit deletion marks. On error the C API does not
	// report how many marks were applied before the failure.
	if n > 0 || err != nil {
		h.saveBlocked = true
	}
	return int(n), err
}

// Save writes a native VSAG index file. If deletion marks may be lost,
// it returns ErrUnsupported without opening the destination.
func (i *Index) Save(path string) error {
	h, done, err := i.acquire(false)
	if err != nil {
		return err
	}
	defer done()
	if path == "" || strings.ContainsRune(path, 0) {
		return ErrInvalid
	}
	if h.saveBlocked {
		return fmt.Errorf("%w: snapshot may lose deletion marks; rebuild a new index from live rows before saving", ErrUnsupported)
	}
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	return check(C.vsag_index_serialize_file(h.ptr, p))
}

func checkFileMetadata(path *C.char, name, config string, dim int) error {
	var raw *C.char
	if err := check(C.vsag_inspect_index_file(path, &raw)); err != nil {
		// The inspector cannot distinguish missing footers from corrupted ones.
		return fmt.Errorf("vsag: inspecting index file: %w", err)
	}
	defer C.vsag_string_destroy(raw)
	return validateMetadata([]byte(C.GoString(raw)), name, config, dim)
}

func validateMetadata(data []byte, name, config string, dim int) error {
	var info struct {
		HasFooter bool   `json:"has_footer"`
		Complete  bool   `json:"metadata_complete"`
		Name      string `json:"index_name"`
		Dim       int    `json:"dim"`
		Metric    string `json:"metric_type"`
		Dtype     string `json:"data_type"`
		Extra     *int   `json:"extra_info_size"`
	}
	if err := json.Unmarshal(data, &info); err != nil {
		return fmt.Errorf("%w: reading index metadata: %w", ErrInvalid, err)
	}
	if !info.HasFooter {
		return fmt.Errorf("%w: missing index footer", ErrInvalid)
	}
	// Native deserialization can restore stored row sizes while retaining
	// the configured query size. Never infer missing layout from config.
	if info.Dim <= 0 || info.Dim != dim {
		return fmt.Errorf("%w: missing or incompatible file dimension (expected %d, got %d)", ErrInvalid, dim, info.Dim)
	}
	if !info.Complete || info.Extra == nil {
		return fmt.Errorf("%w: incomplete index metadata", ErrInvalid)
	}
	// VSAG matches keys exactly. Decoding into a struct would let a later
	// differently cased key override the value used by the native index.
	var fields map[string]json.RawMessage
	if err := json.Unmarshal([]byte(config), &fields); err != nil {
		return fmt.Errorf("%w: reading build configuration: %w", ErrInvalid, err)
	}
	metric, extra, err := metricAndExtra(fields)
	if err != nil {
		return err
	}
	if !strings.EqualFold(info.Name, name) {
		return fmt.Errorf("%w: file index %q does not match %q", ErrInvalid, info.Name, name)
	}
	if info.Metric != metric {
		return fmt.Errorf("%w: file metric %q does not match %q", ErrInvalid, info.Metric, metric)
	}
	// New accepts only float32 vectors.
	if info.Dtype != "float32" {
		return fmt.Errorf("%w: file data type %q does not match float32", ErrInvalid, info.Dtype)
	}
	if *info.Extra != extra {
		return fmt.Errorf("%w: file extra_info_size %d does not match %d", ErrInvalid, *info.Extra, extra)
	}
	return nil
}

// Check both flat build parameters and nested native IO descriptions.
func memoryOnly(value any) bool {
	switch v := value.(type) {
	case []any:
		for _, item := range v {
			if !memoryOnly(item) {
				return false
			}
		}
	case map[string]any:
		for key, item := range v {
			switch {
			case key == "file_path" || strings.HasSuffix(key, "_file_path"):
				return false
			case key == "io_type" || strings.HasSuffix(key, "_io_type"):
				if item != "memory_io" && item != "block_memory_io" {
					return false
				}
			case key == "io_params" || strings.HasSuffix(key, "_io_params"):
				io, ok := item.(map[string]any)
				if !ok || (io["type"] != "memory_io" && io["type"] != "block_memory_io") {
					return false
				}
			}
			if !memoryOnly(item) {
				return false
			}
		}
	}
	return true
}

// Load restores a trusted, immutable snapshot with complete metadata. Publish updates by rename,
// never by writing to the open file. Linux procfs must be available.
func Load(name, config, path string) (*Index, error) {
	if path == "" || strings.ContainsRune(path, 0) {
		return nil, ErrInvalid
	}
	i, err := New(name, config)
	if err != nil {
		return nil, err
	}
	// Avoid blocking on a FIFO before we can check the opened file.
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		i.Close()
		return nil, err
	}
	defer file.Close()
	if err := i.restore(file, name, config); err != nil {
		i.Close()
		return nil, err
	}
	return i, nil
}

func (i *Index) restore(file *os.File, name, config string) error {
	stat, err := file.Stat()
	if err != nil {
		return err
	}
	if !stat.Mode().IsRegular() || stat.Size() == 0 {
		return fmt.Errorf("%w: expected a nonempty regular snapshot file", ErrInvalid)
	}
	// Both C calls reopen by path. Pin the same inode across atomic replacement.
	p := C.CString(fmt.Sprintf("/proc/self/fd/%d", file.Fd()))
	defer C.free(unsafe.Pointer(p))
	if err := checkFileMetadata(p, name, config, i.state.dim); err != nil {
		return err
	}
	return check(C.vsag_index_deserialize_file(i.state.ptr, p))
}
