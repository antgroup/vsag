// Run with go run ./example after building the native library.
package main

import (
	"errors"
	"fmt"
	"log"
	"math/rand"
	"os"
	"path/filepath"

	vsag "github.com/antgroup/vsag/go_bindings"
)

const config = `{"dtype":"float32","metric_type":"l2","dim":32,"index_param":{"base_quantization_type":"fp32","max_degree":16,"ef_construction":100,"build_thread_count":1}}`
const search = `{"hgraph":{"ef_search":64}}`

func run() error {
	dir, err := os.MkdirTemp("", "vsag-example-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "sample.vsag")
	index, err := vsag.New("hgraph", config)
	if err != nil {
		return err
	}
	defer index.Close()

	rng := rand.New(rand.NewSource(42))
	ids := make([]int64, 128)
	vectors := make([]float32, 128*32)
	for j := range ids {
		ids[j] = int64(j)
	}
	for j := range vectors {
		vectors[j] = rng.Float32()
	}
	failed, err := index.Build(ids, vectors)
	if err != nil {
		return err
	}
	if len(failed) > 0 {
		return fmt.Errorf("build rejected %v", failed)
	}
	query := make([]float32, 32)
	failed, err = index.Add([]int64{128}, query)
	if err != nil {
		return err
	}
	if len(failed) > 0 {
		return fmt.Errorf("add rejected %v", failed)
	}
	nearest, err := index.KNN(query, 3, search, nil)
	if err != nil {
		return err
	}
	fmt.Println("Nearest IDs:", nearest.IDs)
	filtered, err := index.BatchKNN(vectors[:64], 3, search, &vsag.Filter{Range: &[2]int64{0, 63}})
	if err != nil {
		return err
	}
	fmt.Println("Filtered rows:", filtered)
	// Snapshot before Remove: deletion marks are in-memory only.
	if err = index.Save(path); err != nil {
		return err
	}
	if err = index.Close(); err != nil {
		return err
	}
	loaded, err := vsag.Load("hgraph", config, path)
	if err != nil {
		return err
	}
	defer loaded.Close()
	result, err := loaded.KNN(vectors[:32], 3, search, nil)
	if err != nil {
		return err
	}
	fmt.Println("Reloaded:", result)
	removed, err := loaded.Remove([]int64{128})
	if errors.Is(err, vsag.ErrUnsupported) {
		fmt.Println("Removal unavailable:", err)
	} else if err != nil {
		return err
	} else {
		fmt.Println("Removed in memory:", removed)
	}
	return nil
}
func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
