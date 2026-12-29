// Package reference runs a native C query loop for differential tests only.
package reference

/*
#cgo CFLAGS: -I${SRCDIR}/../../../include
#cgo LDFLAGS: -lvsag_c
#include <stdlib.h>
#include <vsag/vsag_c_api.h>

static vsag_error_t* repeat_query(vsag_index_t* p, int times,
    float* queries, int n, int dim, int k, char* params, int64_t* ids,
    float* distances, int64_t* counts) {
    for (int i = 0; i < times; ++i) {
        vsag_error_t* err = vsag_index_knn_search_float32(
            p, queries, n, dim, k, params, NULL, ids, distances, counts);
        if (err) return err;
    }
    return NULL;
}
*/
import "C"
import (
	"errors"
	"unsafe"
)

// Query keeps the output buffers alive across iterations of the C loop.
type Query struct {
	Run       func(int) error
	Close     func()
	IDs       []int64
	Distances []float32
	Counts    []int64
}

// Open prepares the reusable input and caller buffers outside the timed loop.
func Open(name, config, path, params string, q []float32, dim, k int) (*Query, error) {
	var p *C.vsag_index_t
	a, b, c, d := C.CString(name), C.CString(config), C.CString(path), C.CString(params)
	defer C.free(unsafe.Pointer(a))
	defer C.free(unsafe.Pointer(b))
	defer C.free(unsafe.Pointer(c))
	cleanup := func() { C.vsag_index_destroy(p); C.free(unsafe.Pointer(d)) }
	err := check(C.vsag_index_create(a, b, &p))
	if err == nil {
		err = check(C.vsag_index_deserialize_file(p, c))
	}
	if err != nil {
		cleanup()
		return nil, err
	}
	n := len(q) / dim
	ids := make([]int64, n*k)
	dist := make([]float32, n*k)
	counts := make([]int64, n)
	run := func(times int) error {
		return check(C.repeat_query(
			p, C.int(times), (*C.float)(unsafe.Pointer(&q[0])),
			C.int(n), C.int(dim), C.int(k), d,
			(*C.int64_t)(unsafe.Pointer(&ids[0])), (*C.float)(unsafe.Pointer(&dist[0])),
			(*C.int64_t)(unsafe.Pointer(&counts[0])),
		))
	}
	return &Query{run, cleanup, ids, dist, counts}, nil
}

func check(e *C.vsag_error_t) error {
	if e == nil {
		return nil
	}
	defer C.vsag_error_destroy(e)
	return errors.New(C.GoString(C.vsag_error_message(e)))
}
