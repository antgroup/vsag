package vsag

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"syscall"
	"testing"
)

const dim = 32
const baseConfig = `{"dtype":"float32","metric_type":"l2","dim":32}`
const hgraphConfig = `{"dtype":"float32","metric_type":"l2","dim":32,"index_param":{"base_quantization_type":"fp32","max_degree":16,"ef_construction":100,"build_thread_count":1}}`
const ivfConfig = `{"dtype":"float32","metric_type":"l2","dim":32,"index_param":{"buckets_count":4,"base_quantization_type":"sq8","use_reorder":false}}`

func data(n int) ([]int64, []float32) {
	rng := rand.New(rand.NewSource(3392))
	ids := make([]int64, n)
	x := make([]float32, n*dim)
	for j := range ids {
		ids[j] = 1<<34 + int64(j)
	}
	for j := range x {
		x[j] = rng.Float32()
	}
	return ids, x
}
func built(t testing.TB, name, config string, n int) (*Index, []int64, []float32) {
	t.Helper()
	i, err := New(name, config)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { i.Close() })
	ids, x := data(n)
	failed, err := i.Build(ids, x)
	if err != nil || len(failed) > 0 {
		t.Fatalf("Build: %v %v", failed, err)
	}
	return i, ids, x
}

var backends = []struct{ name, config, search string }{
	{"brute_force", baseConfig, "{}"},
	{"hgraph", hgraphConfig, `{"hgraph":{"ef_search":64}}`},
	{"ivf", ivfConfig, `{"ivf":{"scan_buckets_count":4}}`},
}

func TestABIVersion(t *testing.T) {
	if err := checkABI(); err != nil {
		t.Fatal(err)
	}
	if err := validateABI(2, 3); !errors.Is(err, ErrABI) {
		t.Fatalf("expected ErrABI, got %v", err)
	}
}

func TestDenseOnly(t *testing.T) {
	const sparse = `{"dtype":"float32","metric_type":"ip","dim":16,"index_param":{"use_reorder":false,"term_id_limit":32}}`
	for _, tc := range []struct{ name, config string }{
		{"sindi", sparse},
		{"sindi_v2", sparse},
		{"hgraph", `{"dim":32,"dtype":"float32","metric_type":"ip","repr":"sparse"}`},
		{"ivf", `{"dim":32,"dtype":"float32","metric_type":"ip","repr":"multi_vector"}`},
	} {
		for _, open := range []func() (*Index, error){
			func() (*Index, error) { return New(tc.name, tc.config) },
			func() (*Index, error) { return Load(tc.name, tc.config, "unused") },
		} {
			got, err := open()
			if got != nil {
				got.Close()
				t.Fatalf("accepted %s %s", tc.name, tc.config)
			}
			if !errors.Is(err, ErrUnsupported) {
				t.Fatalf("%s: expected ErrUnsupported, got %v", tc.name, err)
			}
		}
	}
}

func TestExtraInfoWrites(t *testing.T) {
	config := strings.Replace(hgraphConfig, `"dim":32`, `"dim":32,"extra_info_size":4,"EXTRA_INFO_SIZE":0`, 1)
	i, err := New("hgraph", config)
	if err != nil {
		t.Fatal(err)
	}
	defer i.Close()
	ids, rows := data(2)
	checkWrites := func(index *Index) {
		t.Helper()
		if _, err := index.Build(ids, rows); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("Build: expected ErrUnsupported, got %v", err)
		}
		if _, err := index.Add(ids, rows); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("Add: expected ErrUnsupported, got %v", err)
		}
	}
	checkWrites(i)
	path := filepath.Join(t.TempDir(), "index")
	if err := i.Save(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load("hgraph", config, path)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	checkWrites(loaded)
	checkFilterConflict(t, loaded, `{"hgraph":{"ef_search":64,"use_extra_info_filter":true}}`)
}

func checkFilterConflict(t *testing.T, i *Index, params string) {
	t.Helper()
	ids, rows := data(2)
	for _, f := range []*Filter{
		{IDs: ids[:1]},
		{IDs: ids[:1], Deny: true},
		{Range: &[2]int64{ids[0], ids[1]}},
	} {
		if _, err := i.KNN(rows[:dim], 1, params, f); !errors.Is(err, ErrUnsupported) {
			t.Errorf("KNN %s with %+v: expected ErrUnsupported, got %v", params, f, err)
		}
		if _, err := i.BatchKNN(rows, 1, params, f); !errors.Is(err, ErrUnsupported) {
			t.Errorf("BatchKNN %s with %+v: expected ErrUnsupported, got %v", params, f, err)
		}
	}
}

func TestLoadedBruteForceFilter(t *testing.T) {
	cfg := strings.Replace(baseConfig, "}", `,"extra_info_size":4}`, 1)
	i, err := New("brute_force", cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer i.Close()
	path := filepath.Join(t.TempDir(), "index")
	if err := i.Save(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load("brute_force", cfg, path)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	for _, params := range []string{
		`{"use_extra_info_filter":true}`,
		`{"brute_force":{"use_extra_info_filter":true}}`,
		`{"hgraph":{"use_extra_info_filter":true},"brute_force":{"use_extra_info_filter":false}}`,
		`{"use_extra_info_\u0066ilter":true}`,
	} {
		checkFilterConflict(t, loaded, params)
	}
}

func TestFilterOptionScope(t *testing.T) {
	for _, backend := range []string{"hgraph", "ivf"} {
		h := &handle{backend: backend, extraSize: 4}
		for _, params := range []string{`{"nprobe":10}`, `{"ef_search":64}`, `{"ivf":{},"hgraph":{}}`} {
			if err := h.validateIDFilter(params); err != nil {
				t.Errorf("%s: absent flag in %s: %v", backend, params, err)
			}
		}
		for _, params := range []string{`null`, `[]`, fmt.Sprintf(`{"%s":null}`, backend)} {
			if err := h.validateIDFilter(params); !errors.Is(err, ErrInvalid) {
				t.Errorf("%s: expected invalid options for %s, got %v", backend, params, err)
			}
		}
	}
}

func TestIDFilterModes(t *testing.T) {
	i, ids, rows := built(t, "brute_force", baseConfig, 32)
	deny := &Filter{IDs: ids[:1], Deny: true}
	for _, params := range []string{
		`{"use_extra_info_filter":true}`,
		`{"brute_force":{"use_extra_info_filter":true}}`,
		`{"hgraph":{"use_extra_info_filter":true},"brute_force":{"use_extra_info_filter":false}}`,
		`{"use_extra_info_filter":false}`,
		`{"hgraph":{"use_extra_info_filter":false},"use_extra_info_filter":true}`,
		`{"USE_EXTRA_INFO_FILTER":true}`,
	} {
		got, err := i.KNN(rows[:dim], 1, params, deny)
		if err != nil || len(got.IDs) != 1 || got.IDs[0] == ids[0] {
			t.Fatalf("deny filter %s: %+v %v", params, got, err)
		}
	}
	for _, params := range []string{`{`, `{"brute_force":null}`, `{"use_extra_info_filter":null}`, `{"use_extra_info_filter":"true"}`} {
		if _, err := i.KNN(rows[:dim], 1, params, deny); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected invalid filter mode for %s, got %v", params, err)
		}
	}
	got, err := i.KNN(rows[:dim], 1, `{"use_extra_info_filter":true}`, nil)
	if err != nil || len(got.IDs) != 1 || got.IDs[0] != ids[0] {
		t.Fatalf("unfiltered query: %+v %v", got, err)
	}
}

func TestExtraInfoSize(t *testing.T) {
	for _, size := range []string{"-1", "null", `"4"`} {
		cfg := strings.Replace(baseConfig, "}", `,"extra_info_size":`+size+"}", 1)
		got, err := New("brute_force", cfg)
		if got != nil {
			got.Close()
			t.Fatalf("accepted extra_info_size=%s", size)
		}
		if !errors.Is(err, ErrInvalid) {
			t.Fatalf("extra_info_size=%s: %v", size, err)
		}
	}
	cfg := strings.Replace(baseConfig, "}", `,"extra_info_size":0}`, 1)
	i, _, _ := built(t, "brute_force", cfg, 2)
	if rejected, err := i.Add([]int64{42}, make([]float32, dim)); err != nil || len(rejected) != 0 {
		t.Fatalf("Add with zero extra_info_size: %v %v", rejected, err)
	}
}

func TestRequiredMetric(t *testing.T) {
	footer := []byte(`{"has_footer":true,"metric_type":null}`)
	for _, config := range []string{
		`{"dim":32,"dtype":"float32"}`,
		`{"dim":32,"dtype":"float32","METRIC_TYPE":"l2"}`,
		`{"dim":32,"dtype":"float32","metric_type":null}`,
	} {
		if err := validateMetadata(footer, "brute_force", config, dim); !errors.Is(err, ErrInvalid) {
			t.Errorf("expected invalid metric for %s, got %v", config, err)
		}
		for _, open := range []func() (*Index, error){
			func() (*Index, error) { return New("brute_force", config) },
			func() (*Index, error) { return Load("brute_force", config, "unused") },
		} {
			got, err := open()
			if got != nil {
				got.Close()
				t.Fatalf("accepted %s", config)
			}
			if !errors.Is(err, ErrInvalid) {
				t.Fatalf("%s: expected ErrInvalid, got %v", config, err)
			}
		}
	}
}

func TestMemoryOnlyStorage(t *testing.T) {
	dir := t.TempDir()
	backing := filepath.Join(dir, "producer")
	const contents = "newer producer data"
	if err := os.WriteFile(backing, []byte(contents), 0600); err != nil {
		t.Fatal(err)
	}
	for _, storage := range []string{
		fmt.Sprintf(`"base_io_type":"buffer_io","base_file_path":%q`, backing),
		fmt.Sprintf(`"base_io_type":"mmap_io","base_file_path":%q`, backing),
		`"graph_io_type":"mmap_io"`,
		`"precise_io_type":"async_io"`,
		`"raw_vector_file_path":"unused"`,
		`"base_codes":{"io_params":{"type":"uring_io"}}`,
		`"layers":[{"supplement_io_params":{"type":"buffer_io"}}]`,
	} {
		for _, tc := range backends {
			config := strings.Replace(tc.config, `"index_param":{`, `"index_param":{`+storage+",", 1)
			if tc.name == "brute_force" {
				config = strings.TrimSuffix(tc.config, "}") + `,"index_param":{` + storage + "}}"
			}
			for _, open := range []func() (*Index, error){
				func() (*Index, error) { return New(tc.name, config) },
				func() (*Index, error) { return Load(tc.name, config, filepath.Join(dir, "missing")) },
			} {
				got, err := open()
				if got != nil {
					got.Close()
					t.Fatalf("%s accepted %s", tc.name, storage)
				}
				if !errors.Is(err, ErrUnsupported) {
					t.Fatalf("%s %s: expected ErrUnsupported, got %v", tc.name, storage, err)
				}
			}
		}
	}
	if data, err := os.ReadFile(backing); err != nil || string(data) != contents {
		t.Fatalf("producer file changed: %q, %v", data, err)
	}
	config := strings.Replace(hgraphConfig, `"index_param":{`, `"repr":"dense","index_param":{"base_io_type":"memory_io",`, 1)
	if got, err := Load("hgraph", config, filepath.Join(dir, "missing")); !errors.Is(err, os.ErrNotExist) {
		if got != nil {
			got.Close()
		}
		t.Fatalf("expected in-memory configuration to reach file open, got %v", err)
	}
}

func TestRestorePinsSnapshot(t *testing.T) {
	dir := t.TempDir()
	path, next := filepath.Join(dir, "current"), filepath.Join(dir, "next")
	src, ids, rows := built(t, "brute_force", baseConfig, 32)
	if err := src.Save(path); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	const small = `{"dtype":"float32","metric_type":"l2","dim":16}`
	replacement, err := New("brute_force", small)
	if err != nil {
		t.Fatal(err)
	}
	defer replacement.Close()
	if rejected, err := replacement.Build(ids[:1], rows[:16]); err != nil || len(rejected) != 0 {
		t.Fatalf("replacement build: %v %v", rejected, err)
	}
	if err := replacement.Save(next); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(next, path); err != nil {
		t.Fatal(err)
	}
	dst, err := New("brute_force", baseConfig)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()
	if err := dst.restore(file, "brute_force", baseConfig); err != nil {
		t.Fatal(err)
	}
	result, err := dst.KNN(rows[dim:2*dim], 1, "{}", nil)
	if err != nil || len(result.IDs) != 1 || result.IDs[0] != ids[1] {
		t.Fatalf("original snapshot: %v %v", result, err)
	}
	if got, err := Load("brute_force", baseConfig, path); got != nil || !errors.Is(err, ErrInvalid) {
		if got != nil {
			got.Close()
		}
		t.Fatalf("expected replacement dimension mismatch, got %v", err)
	}
}

func TestLoadRejectsIncompatibleFiles(t *testing.T) {
	i, _, _ := built(t, "brute_force", baseConfig, 32)
	path := filepath.Join(t.TempDir(), "index")
	if err := i.Save(path); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ name, config string }{
		{"hgraph", hgraphConfig},
		{"brute_force", strings.Replace(baseConfig, "l2", "ip", 1)},
	} {
		got, err := Load(tc.name, tc.config, path)
		if got != nil {
			got.Close()
			t.Fatalf("loaded incompatible index with %s %s", tc.name, tc.config)
		}
		if !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid, got %v", err)
		}
	}
	buf, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	clear(buf[len(buf)-8:])
	if err := os.WriteFile(path, buf, 0600); err != nil {
		t.Fatal(err)
	}
	got, err := Load("brute_force", baseConfig, path)
	if got != nil {
		got.Close()
		t.Fatal("loaded a damaged footer")
	}
	var native *NativeError
	if !errors.As(err, &native) || !strings.Contains(err.Error(), "inspecting index file") {
		t.Fatalf("expected native inspection error, got %v", err)
	}
}

func TestLoadRejectsNonSnapshots(t *testing.T) {
	dir := t.TempDir()
	empty, fifo := filepath.Join(dir, "empty"), filepath.Join(dir, "fifo")
	if err := os.WriteFile(empty, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mkfifo(fifo, 0600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{dir, empty, fifo} {
		if got, err := Load("brute_force", baseConfig, path); got != nil || !errors.Is(err, ErrInvalid) {
			t.Fatalf("Load(%q): expected ErrInvalid, got %v", path, err)
		}
	}
}

func TestLoadRequiresDimension(t *testing.T) {
	i, _, _ := built(t, "hgraph", hgraphConfig, 32)
	path := filepath.Join(t.TempDir(), "index")
	if err := i.Save(path); err != nil {
		t.Fatal(err)
	}
	buf, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Simulate an older, readable footer without dim. Keep its length
	// and checksum valid so the inspector can still read the other fields.
	end := len(buf)
	order := binary.NativeEndian
	size := order.Uint64(buf[end-16:])
	if size < 36 || size > uint64(end) {
		t.Fatalf("invalid footer length %d", size)
	}
	metadata := buf[end-int(size)+16 : end-20]
	pos := bytes.Index(metadata, []byte(`"dim"`))
	if pos < 0 {
		t.Fatal("missing dimension in original footer")
	}
	copy(metadata[pos:], `"old"`)
	order.PutUint32(buf[end-20:], crc32.ChecksumIEEE(metadata))
	if err := os.WriteFile(path, buf, 0600); err != nil {
		t.Fatal(err)
	}
	for _, cfg := range []string{hgraphConfig, strings.Replace(hgraphConfig, `"dim":32`, `"dim":16`, 1)} {
		got, err := Load("hgraph", cfg, path)
		if got != nil {
			got.Close()
			t.Fatal("loaded a snapshot without a verified dimension")
		}
		if !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected metadata rejection, got %v", err)
		}
	}
}

const validFooter = `{"has_footer":true,"metadata_complete":true,"index_name":"brute_force","dim":32,"metric_type":"l2","data_type":"float32","extra_info_size":0}`

func TestMetadataConfigErrors(t *testing.T) {
	footer := []byte(validFooter)
	var syntaxErr *json.SyntaxError
	var typeErr *json.UnmarshalTypeError
	for _, tc := range []struct {
		config string
		target any
	}{
		{`{"metric_type":`, &syntaxErr},
		{`{"metric_type":42}`, &typeErr},
		{`{"metric_type":"l2","extra_info_size":"bad"}`, &typeErr},
	} {
		err := validateMetadata(footer, "brute_force", tc.config, dim)
		if !errors.Is(err, ErrInvalid) || !errors.As(err, tc.target) {
			t.Errorf("expected ErrInvalid and JSON cause for %q, got %v", tc.config, err)
		}
	}
}

func TestMetadataExactConfigKeys(t *testing.T) {
	const config = `{"metric_type":"l2","METRIC_TYPE":"cosine","extra_info_size":4,"Extra_Info_Size":8}`
	footer := strings.Replace(validFooter, `"extra_info_size":0`, `"extra_info_size":4`, 1)
	for _, footer := range []string{
		strings.Replace(footer, "l2", "cosine", 1),
		strings.Replace(footer, ":4", ":8", 1),
	} {
		if err := validateMetadata([]byte(footer), "brute_force", config, dim); !errors.Is(err, ErrInvalid) {
			t.Errorf("expected mismatch for %s, got %v", footer, err)
		}
	}
	if err := validateMetadata([]byte(footer), "brute_force", config, dim); err != nil {
		t.Fatalf("exact keys should match: %v", err)
	}
}

func TestMetadataCompatibility(t *testing.T) {
	for _, tc := range backends {
		footer := strings.Replace(validFooter, "brute_force", tc.name, 1)
		if err := validateMetadata([]byte(footer), tc.name, tc.config, dim); err != nil {
			t.Fatal(err)
		}
		for key, wrong := range map[string]any{
			"has_footer": false, "metadata_complete": false, "index_name": "",
			"dim": 16, "data_type": "int8", "metric_type": "ip", "extra_info_size": 8,
		} {
			var fields map[string]any
			if err := json.Unmarshal([]byte(footer), &fields); err != nil {
				t.Fatal(err)
			}
			checkRejected := func() {
				t.Helper()
				data, err := json.Marshal(fields)
				if err != nil {
					t.Fatal(err)
				}
				if err := validateMetadata(data, tc.name, tc.config, dim); !errors.Is(err, ErrInvalid) {
					t.Errorf("expected ErrInvalid for %s, got %v", data, err)
				}
			}
			delete(fields, key)
			checkRejected()
			for _, value := range []any{wrong, nil, []int{}} {
				fields[key] = value
				checkRejected()
			}
		}
	}
}

func TestBackends(t *testing.T) {
	for _, tc := range backends {
		t.Run(tc.name, func(t *testing.T) {
			i, ids, x := built(t, tc.name, tc.config, 512)
			batch, err := i.BatchKNN(x[:2*dim], 5, tc.search, nil)
			if err != nil {
				t.Fatal(err)
			}
			for j, r := range batch {
				single, err := i.KNN(x[j*dim:(j+1)*dim], 5, tc.search, nil)
				if err != nil || r.Count != 5 || len(r.IDs) != 5 || r.IDs[0] != ids[j] || !reflect.DeepEqual(single, r) {
					t.Fatalf("row %d: %+v %+v %v", j, r, single, err)
				}
			}
			if tc.name == "ivf" {
				// A missing IVF section is a native parameter error, not a filter conflict.
				_, err := i.KNN(x[:dim], 1, `{"nprobe":10}`, &Filter{IDs: ids[:1]})
				var native *NativeError
				if !errors.As(err, &native) {
					t.Fatalf("expected native IVF validation, got %v", err)
				}
				checkFilterConflict(t, i, `{"ivf":{"disable_bucket_scan":true,"scan_buckets_count":3}}`)
				routed, err := i.BatchKNN(x[:2*dim], 1, `{"ivf":{"disable_bucket_scan":true,"scan_buckets_count":3}}`, nil)
				if err != nil {
					t.Fatal(err)
				}
				for _, r := range routed {
					if r.Count != 3 || len(r.IDs) != 1 || cap(r.Distances) != 1 {
						t.Fatalf("routing: %+v", r)
					}
				}
			}
			path := filepath.Join(t.TempDir(), "index")
			if err := i.Save(path); err != nil {
				t.Fatal(err)
			}
			compareC(t, tc.name, tc.config, path, tc.search, x[:2*dim], batch)
			wrongDim := strings.Replace(tc.config, `"dim":32`, `"dim":16`, 1)
			wrong, err := Load(tc.name, wrongDim, path)
			if wrong != nil || !errors.Is(err, ErrInvalid) {
				if wrong != nil {
					wrong.Close()
				}
				t.Fatalf("expected dimension mismatch, got %v, %v", wrong, err)
			}
			restored, err := Load(tc.name, tc.config, path)
			if err != nil {
				t.Fatal(err)
			}
			defer restored.Close()
			if tc.name == "hgraph" || tc.name == "brute_force" {
				params := `{"hgraph":{"ef_search":64,"use_extra_info_filter":true}}`
				got, err := restored.BatchKNN(x[:2*dim], 1, params, &Filter{IDs: ids[:2], Deny: true})
				if err != nil || len(got) != 2 {
					t.Fatalf("payload-free search: %v %v", got, err)
				}
				for _, row := range got {
					if len(row.IDs) != 1 || row.IDs[0] == ids[0] || row.IDs[0] == ids[1] {
						t.Fatalf("ID filter was not applied: %v", row)
					}
				}
			}
			again, err := restored.BatchKNN(x[:2*dim], 5, tc.search, nil)
			if err != nil || !reflect.DeepEqual(batch, again) {
				t.Fatalf("reload: %v %v / %v", err, batch, again)
			}
		})
	}
}

func TestBackendMutationsAndFilters(t *testing.T) {
	for _, tc := range backends {
		t.Run(tc.name, func(t *testing.T) {
			i, ids, x := built(t, tc.name, tc.config, 512)
			q := x[:dim]
			for _, f := range []*Filter{{IDs: ids[:1]}, {Range: &[2]int64{ids[0], ids[0]}}, {Deny: true, IDs: ids[:1]}} {
				r, e := i.KNN(q, 3, tc.search, f)
				if e != nil || len(r.IDs) == 0 {
					t.Errorf("filter: %v %v", r, e)
					continue
				}
				for _, id := range r.IDs {
					if (id == ids[0]) == f.Deny {
						t.Errorf("unexpected filter result %v", r)
					}
				}
			}
			v := make([]float32, dim)
			failed, e := i.Add([]int64{123}, v)
			if e != nil || len(failed) != 0 {
				t.Errorf("add: %v %v", failed, e)
				return
			}
			before, e := i.KNN(v, 3, tc.search, nil)
			if e != nil || len(before.IDs) == 0 || before.IDs[0] != 123 {
				t.Errorf("after add: %v %v", before, e)
				return
			}
			copyIDs := append([]int64(nil), before.IDs...)
			n, e := i.Remove([]int64{123})
			if e != nil || n != 1 {
				t.Errorf("remove: %d %v", n, e)
			} else {
				after, e := i.KNN(v, 3, tc.search, nil)
				if e != nil || len(after.IDs) == 0 {
					t.Errorf("after removal: %v %v", after, e)
				}
				for _, id := range after.IDs {
					if id == 123 {
						t.Error("deleted ID returned")
					}
				}
			}
			i.Close()
			if !reflect.DeepEqual(copyIDs, before.IDs) {
				t.Error("output changed after close")
			}
		})
	}
}

func TestRemovalNativeError(t *testing.T) {
	const cfg = `{"dtype":"float32","metric_type":"l2","dim":4,"index_param":{"base_quantization_type":"fp32","use_attribute_filter":true}}`
	i, err := New("brute_force", cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer i.Close()
	var native *NativeError
	if _, err := i.Remove([]int64{0}); !errors.As(err, &native) {
		t.Fatalf("expected native removal error, got %v", err)
	}
	if err := i.Save(filepath.Join(t.TempDir(), "unsafe")); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("Save after native removal error: %v", err)
	}
}

func TestRemovalSnapshot(t *testing.T) {
	for _, tc := range backends {
		t.Run(tc.name, func(t *testing.T) {
			i, ids, x := built(t, tc.name, tc.config, 512)
			if _, err := i.Remove(nil); !errors.Is(err, ErrInvalid) {
				t.Fatalf("empty remove: %v", err)
			}
			if n, err := i.Remove([]int64{123}); err != nil || n != 0 {
				t.Fatalf("missing ID: %d %v", n, err)
			}
			dir := t.TempDir()
			path := filepath.Join(dir, "before.vsag")
			if err := i.Save(path); err != nil {
				t.Fatal(err)
			}
			readSnapshot := func() []byte {
				t.Helper()
				b, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				return b
			}
			before := readSnapshot()
			alias := *i
			if n, err := alias.Remove([]int64{ids[0], ids[0], 123}); err != nil || n != 1 {
				t.Fatalf("mixed remove: %d %v", n, err)
			}
			if n, err := i.Remove(ids[:1]); err != nil || n != 0 {
				t.Fatalf("repeat remove: %d %v", n, err)
			}
			if rejected, err := i.Add([]int64{123}, x[:dim]); err != nil || len(rejected) != 0 {
				t.Fatalf("add after removal: %v %v", rejected, err)
			}
			if err := i.Save(path); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("overwrite after removal: %v", err)
			}
			if !bytes.Equal(before, readSnapshot()) {
				t.Fatal("rejected Save changed the original snapshot")
			}
			loaded, err := Load(tc.name, tc.config, path)
			if err != nil {
				t.Fatal(err)
			}
			defer loaded.Close()
			result, err := loaded.KNN(x[:dim], 1, tc.search, nil)
			if err != nil || len(result.IDs) != 1 || result.IDs[0] != ids[0] {
				t.Fatalf("original snapshot: %v %v", result, err)
			}
			fresh := filepath.Join(dir, "new.vsag")
			if err := loaded.Save(fresh); err != nil {
				t.Fatal(err)
			}
			if n, err := loaded.Remove(ids[:2]); err != nil || n != 2 {
				t.Fatalf("remove after load: %d %v", n, err)
			}
			missing := filepath.Join(dir, "missing.vsag")
			if err := loaded.Save(missing); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("new snapshot after removal: %v", err)
			}
			if _, err := os.Stat(missing); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("rejected Save touched destination: %v", err)
			}
		})
	}
}

func TestKnownSquaredL2(t *testing.T) {
	i, err := New("brute_force", `{"dtype":"float32","metric_type":"l2","dim":2}`)
	if err != nil {
		t.Fatal(err)
	}
	defer i.Close()
	failed, err := i.Build([]int64{40, 10, 20}, []float32{3, 4, 1, 0, 0, 2})
	if err != nil || len(failed) > 0 {
		t.Fatal(failed, err)
	}
	// From (0,0) the squared distances are 25, 1 and 4.
	got, err := i.KNN([]float32{0, 0}, 3, "{}", nil)
	want := Result{IDs: []int64{10, 20, 40}, Distances: []float32{1, 4, 25}, Count: 3}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v, want %+v, err %v", got, want, err)
	}
	r, err := i.KNN([]float32{0, 0}, 3, "{}", &Filter{IDs: []int64{40}})
	if err != nil || len(r.IDs) != 1 || cap(r.IDs) != 1 || r.IDs[0] != 40 {
		t.Fatal(r, err)
	}
}

func TestResultLimit(t *testing.T) {
	i, _, x := built(t, "brute_force", baseConfig, 8)
	if fitsResultLimit(math.MaxInt, math.MaxInt, math.MaxInt) || fitsResultLimit(10000, 10000, DefaultResultLimit) {
		t.Fatal("oversized result accepted")
	}
	if _, err := i.KNN(x[:dim], DefaultResultLimit/12+1, "{}", nil); !errors.Is(err, ErrResultTooLarge) {
		t.Fatal(err)
	}
	alias := *i
	// On linux/amd64 each row has 56 bytes of Result and 8 of count.
	const twoRows = 2 * (56 + 8 + 3*12)
	if err := alias.SetResultLimit(twoRows); err != nil {
		t.Fatal(err)
	}
	if _, err := i.BatchKNN(x[:2*dim], 3, "{}", nil); err != nil {
		t.Fatal(err)
	}
	if err := i.SetResultLimit(twoRows - 1); err != nil {
		t.Fatal(err)
	}
	if _, err := alias.BatchKNN(x[:2*dim], 3, "{}", nil); !errors.Is(err, ErrResultTooLarge) {
		t.Fatal(err)
	}
	if err := i.SetResultLimit(0); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	i.Close()
	if err := i.SetResultLimit(100); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
}

func TestDimensionLimits(t *testing.T) {
	// Check accepted boundaries without allocating a multi-gigabyte row.
	for metric, limit := range map[string]int{"l2": 1073741823, "ip": 1073741823, "cosine": 1073741822} {
		for _, d := range []int{1, limit} {
			if err := validateDimension(d, metric); err != nil {
				t.Fatalf("%s dim %d: %v", metric, d, err)
			}
		}
		for _, d := range []int{-1, 0, limit + 1, 1073741825, math.MaxInt} {
			if err := validateDimension(d, metric); !errors.Is(err, ErrInvalid) {
				t.Fatalf("%s dim %d: expected ErrInvalid, got %v", metric, d, err)
			}
			config := fmt.Sprintf(`{"dtype":"float32","metric_type":%q,"dim":%d}`, metric, d)
			if idx, err := New("brute_force", config); idx != nil || !errors.Is(err, ErrInvalid) {
				t.Fatalf("New(%s): expected ErrInvalid, got %v", config, err)
			}
			if idx, err := Load("brute_force", config, "unused"); idx != nil || !errors.Is(err, ErrInvalid) {
				t.Fatalf("Load(%s): expected ErrInvalid, got %v", config, err)
			}
		}
	}
}

func TestInvalidInputs(t *testing.T) {
	for _, cfg := range []string{"!", `{"dim":0,"dtype":"float32"}`, `{"dim":1,"dtype":"int8"}`, `{"dim":1,"dtype":"float32","metric_type":"invalid"}`} {
		if i, err := New("brute_force", cfg); err == nil {
			i.Close()
			t.Fatal(cfg)
		}
	}
	i, ids, x := built(t, "brute_force", baseConfig, 8)
	if _, err := i.Add(ids, x[1:]); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	if _, err := i.Build(nil, nil); !errors.Is(err, ErrInvalid) {
		t.Fatal(err)
	}
	for _, q := range [][]float32{nil, x, x[:dim-1]} {
		if _, err := i.KNN(q, 2, "{}", nil); !errors.Is(err, ErrInvalid) {
			t.Fatal(err)
		}
	}
	for _, k := range []int{-1, 0, 1 << 40} {
		if _, err := i.BatchKNN(x, k, "{}", nil); !errors.Is(err, ErrInvalid) {
			t.Fatal(err)
		}
	}
	for _, f := range []*Filter{{}, {Range: &[2]int64{2, 1}}} {
		if _, err := i.KNN(x[:dim], 1, "{}", f); !errors.Is(err, ErrInvalid) {
			t.Fatal(err)
		}
	}
	if _, err := Load("brute_force", baseConfig, filepath.Join(t.TempDir(), "absent")); err == nil {
		t.Fatal("loaded missing file")
	}
}

func TestConcurrentClose(t *testing.T) {
	i, ids, x := built(t, "brute_force", baseConfig, 128)
	alias := *i
	var wg sync.WaitGroup
	ready := make(chan struct{}, 8)
	for j := 0; j < cap(ready); j++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for n := 0; n < 100; n++ {
				_, err := alias.BatchKNN(x, 3, "{}", nil)
				if n == 0 {
					ready <- struct{}{}
				}
				if errors.Is(err, ErrClosed) {
					return
				}
				if err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	for j := 0; j < cap(ready); j++ {
		<-ready
	}
	if err := i.Close(); err != nil {
		t.Error(err)
	}
	wg.Wait()
	if err := alias.Close(); err != nil {
		t.Fatal(err)
	}
	_, e1 := i.KNN(x[:dim], 1, "{}", nil)
	_, e2 := i.Build(ids, x)
	_, e3 := i.Add(ids, x)
	_, e4 := i.Remove(ids)
	for j, err := range []error{e1, e2, e3, e4, i.Save("closed")} {
		if !errors.Is(err, ErrClosed) {
			t.Fatalf("operation %d after close: %v", j, err)
		}
	}
}
