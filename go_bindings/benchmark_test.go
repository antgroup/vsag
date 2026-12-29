package vsag

import (
	"fmt"
	"path/filepath"
	"slices"
	"testing"

	"github.com/antgroup/vsag/go_bindings/internal/reference"
)

func compareC(t *testing.T, name, cfg, path, params string, q []float32, want []Result) {
	t.Helper()
	const k = 5
	ref, err := reference.Open(name, cfg, path, params, q, dim, k)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	if err = ref.Run(1); err != nil {
		t.Fatal(err)
	}
	for j, r := range want {
		start := j * k
		end := start + len(r.IDs)
		if ref.Counts[j] != r.Count || !slices.Equal(r.IDs, ref.IDs[start:end]) || !slices.Equal(r.Distances, ref.Distances[start:end]) {
			t.Fatalf("C mismatch on row %d: Go %+v C %v %v count %d", j, r, ref.IDs[start:end], ref.Distances[start:end], ref.Counts[j])
		}
	}
}

func BenchmarkSearch(b *testing.B) {
	i, _, x := built(b, "brute_force", baseConfig, 1024)
	path := filepath.Join(b.TempDir(), "index")
	if err := i.Save(path); err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{1, 32} {
		q := x[:n*dim]
		b.Run(fmt.Sprintf("rows=%d", n), func(b *testing.B) {
			b.Run("C", func(b *testing.B) {
				ref, err := reference.Open("brute_force", baseConfig, path, "{}", q, dim, 5)
				if err != nil {
					b.Fatal(err)
				}
				defer ref.Close()
				if err = ref.Run(1); err != nil {
					b.Fatal(err)
				}
				b.ResetTimer()
				if err = ref.Run(b.N); err != nil {
					b.Fatal(err)
				}
				b.StopTimer()
				b.ReportMetric(float64(n*b.N)/b.Elapsed().Seconds(), "queries/s")
			})
			b.Run("Go", func(b *testing.B) {
				b.ResetTimer()
				for j := 0; j < b.N; j++ {
					var err error
					if n == 1 {
						_, err = i.KNN(q, 5, "{}", nil)
					} else {
						_, err = i.BatchKNN(q, 5, "{}", nil)
					}
					if err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				b.ReportMetric(float64(n*b.N)/b.Elapsed().Seconds(), "queries/s")
			})
		})
	}
}
