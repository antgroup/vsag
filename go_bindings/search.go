package vsag

/*
#include <stdlib.h>
#include <vsag/vsag_c_api.h>
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unsafe"
)

// Filter selects an inclusive range or a list. A nil *Filter accepts all IDs.
type Filter struct {
	IDs   []int64
	Deny  bool
	Range *[2]int64
}

func (f *Filter) create() (*C.vsag_filter_t, error) {
	if f == nil {
		return nil, nil
	}
	var p *C.vsag_filter_t
	if f.Range != nil {
		if f.Deny || f.IDs != nil || f.Range[0] > f.Range[1] {
			return nil, ErrInvalid
		}
		err := check(C.vsag_filter_create_id_range(C.int64_t(f.Range[0]), C.int64_t(f.Range[1]), &p))
		return p, err
	}
	if len(f.IDs) == 0 {
		return nil, fmt.Errorf("%w: empty ID list", ErrInvalid)
	}
	mode := C.int32_t(C.VSAG_FILTER_ALLOW)
	if f.Deny {
		mode = C.VSAG_FILTER_DENY
	}
	err := check(C.vsag_filter_create_id_list(idPtr(f.IDs), C.uint64_t(len(f.IDs)), mode, &p))
	return p, err
}

// Result owns its slices. Count can exceed len(IDs) for IVF bucket routing.
type Result struct {
	IDs       []int64
	Distances []float32
	Count     int64
}

// DefaultResultLimit bounds Go output buffers for a single search, in bytes.
const DefaultResultLimit = 64 << 20

// SetResultLimit changes the per-call byte budget for this index and its aliases.
// It does not bound concurrent calls, input buffers or backend allocations.
func (i *Index) SetResultLimit(bytes int) error {
	h, done, err := i.acquire(false)
	if err != nil {
		return err
	}
	defer done()
	if bytes <= 0 {
		return ErrInvalid
	}
	h.resultLimit = bytes
	return nil
}

// Divide before multiplying: even a request that cannot fit in an int
// must be rejected before allocating its buffers.
func fitsResultLimit(n, k, limit int) bool {
	const perRow = int(unsafe.Sizeof(Result{}) + unsafe.Sizeof(int64(0)))
	const perNeighbor = int(unsafe.Sizeof(int64(0)) + unsafe.Sizeof(float32(0)))
	return n > 0 && k > 0 && limit/n >= perRow && k <= (limit/n-perRow)/perNeighbor
}

// ID filters cannot evaluate payloads or bucket IDs. Match the native option
// scope, including BruteForce's hgraph > brute_force > root precedence.
func validateIDFilter(backend, params string) error {
	if params == "" || params == "{}" {
		return nil
	}
	var root map[string]any
	if err := json.Unmarshal([]byte(params), &root); err != nil {
		return fmt.Errorf("%w: reading search parameters: %w", ErrInvalid, err)
	}
	options := root
	flag := "use_extra_info_filter"
	switch backend {
	case "ivf":
		options, _ = root["ivf"].(map[string]any)
		flag = "disable_bucket_scan"
	case "hgraph":
		options, _ = root["hgraph"].(map[string]any)
	case "brute_force":
		if section, ok := root["hgraph"]; ok {
			options, _ = section.(map[string]any)
		} else if section, ok := root["brute_force"]; ok {
			options, _ = section.(map[string]any)
		}
	}
	if options == nil {
		return fmt.Errorf("%w: expected a search options object for %s", ErrInvalid, backend)
	}
	if value, present := options[flag]; present {
		enabled, ok := value.(bool)
		if !ok {
			return fmt.Errorf("%w: %s must be a boolean", ErrInvalid, flag)
		}
		if enabled {
			return fmt.Errorf("%w: ID filters are incompatible with %s", ErrUnsupported, flag)
		}
	}
	return nil
}

// KNN searches one vector.
func (i *Index) KNN(query []float32, k int, params string, f *Filter) (Result, error) {
	results, err := i.search(query, k, params, f, true)
	if err != nil {
		return Result{}, err
	}
	return results[0], nil
}

// BatchKNN searches contiguous rows with one native call, in input order.
func (i *Index) BatchKNN(queries []float32, k int, params string, f *Filter) ([]Result, error) {
	return i.search(queries, k, params, f, false)
}

func (i *Index) search(q []float32, k int, params string, f *Filter, single bool) ([]Result, error) {
	h, done, err := i.acquire(true)
	if err != nil {
		return nil, err
	}
	defer done()
	n := len(q) / h.dim
	if n == 0 || len(q)%h.dim != 0 || (single && n != 1) || k <= 0 || uint64(k) > math.MaxUint32 || strings.ContainsRune(params, 0) {
		return nil, fmt.Errorf("%w: invalid query shape, k or parameters", ErrInvalid)
	}
	if !fitsResultLimit(n, k, h.resultLimit) {
		return nil, fmt.Errorf("%w: rows=%d k=%d limit=%d bytes", ErrResultTooLarge, n, k, h.resultLimit)
	}
	if f != nil {
		if err := validateIDFilter(h.backend, params); err != nil {
			return nil, err
		}
	}
	filter, err := f.create()
	if err != nil {
		return nil, err
	}
	if filter != nil {
		defer C.vsag_filter_destroy(filter)
	}
	p := C.CString(params)
	defer C.free(unsafe.Pointer(p))
	ids := make([]int64, n*k)
	distances := make([]float32, n*k)
	counts := make([]int64, n)
	err = check(C.vsag_index_knn_search_float32(
		h.ptr, floatPtr(q), C.uint64_t(n), C.uint64_t(h.dim), C.int64_t(k),
		p, filter, idPtr(ids), floatPtr(distances), idPtr(counts),
	))
	if err != nil {
		return nil, err
	}
	rows := make([]Result, n)
	for j, count := range counts {
		if count < 0 {
			return nil, fmt.Errorf("vsag: negative native count %d", count)
		}
		start := j * k
		end := start + int(min(count, int64(k)))
		rows[j] = Result{ids[start:end:end], distances[start:end:end], count}
	}
	return rows, nil
}
