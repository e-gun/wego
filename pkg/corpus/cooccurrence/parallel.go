// Copyright © 2020 wego authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package co provides a co-occurrence counter for word bigrams appearing within
// a sliding window. Word pairs are encoded as uint64 keys so that counts can be
// stored efficiently in a hash map. Two counting modes are supported: simple
// increment per occurrence, and proximity-weighted (inverse distance) counting.
package co

import (
	"math"
	"runtime"
	"sync"

	"github.com/e-gun/wego/pkg/corpus/cooccurrence/encode"
)

// BuildParallel constructs co-occurrence counts from an indexed document
// by sharding across CPU cores.  Each goroutine writes to its own local map;
// results are merged into cooc on the caller's goroutine after all workers
// finish, so this function is NOT goroutine-safe with respect to `cooc`.
func BuildParallel(cooc *Cooccurrence, idoc []int, typ CountType, window int) {
	n := len(idoc)
	if n == 0 {
		return
	}

	workers := runtime.NumCPU()

	// Decide how many workers are actually useful.
	// Each start position produces at most (window - 1) bigram pairs, so we
	// divide by a conservative per-worker minimum to avoid excessive goroutines
	// on short documents where the overhead would dominate.
	minWorkPerWorker := 5_000 // approximate start-positions that make a goroutine worthwhile
	maxWorkers := n / minWorkPerWorker
	if maxWorkers < 1 {
		maxWorkers = 1
	}
	if workers > maxWorkers {
		workers = maxWorkers
	}

	// Divide the document into roughly equal-sized chunks; round up so no words are left out.
	chunkSize := (n + workers - 1) / workers

	// localMap is a per-worker result that avoids contention by keeping each
	// goroutine's map independent until the final merge phase.
	type localMap struct{ m map[uint64]float64 }
	results := make(chan localMap, workers)

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * chunkSize
		end := start + chunkSize
		if start >= n {
			break
		}
		if end > n {
			end = n
		}

		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			// Estimate unique bigrams per worker: each of the (e-s) start
			// positions produces at most window neighbours.
			cap := (e - s) * window
			m := make(map[uint64]float64, cap)

			// Scan the assigned chunk [s, e). For each word at position i, look
			// ahead up to `window` positions to form bigrams with all words in
			// (i, i+window]. This avoids double-counting by only considering pairs
			// where j > i.
			for i := s; i < e; i++ {
				for j := i + 1; j < n && j <= i+window; j++ {
					enc := encode.EncodeBigram(uint64(idoc[i]), uint64(idoc[j]))
					switch typ {
					case Increment:
						m[enc] += 1
					case Proximity:
						// diff is the difference of word *IDs*, not positions.
						// When both positions hold the same word (diff == 0) we skip
						// to avoid a division-by-zero.
						diff := idoc[i] - idoc[j]
						if diff != 0 {
							m[enc] += 1.0 / math.Abs(float64(diff))
						}
					}
				}
			}
			results <- localMap{m: m}
		}(start, end)
	}

	wg.Wait()
	close(results)

	// Merge results sequentially into the target Cooccurrence.
	// Each local map's entries are added to the corresponding encoded key
	// in the shared map, accumulating counts from all workers.
	for res := range results {
		for k, v := range res.m {
			cooc.ma[k] += v
		}
	}
}
