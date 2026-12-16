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

// Package modelutil provides shared utilities for model training, including
// thread-safe random number generation, index partitioning across goroutines,
// atomic training counters, and pooled vector allocations to reduce GC pressure.
package modelutil

import (
	"math"
	"sync/atomic"
)

// rng is a monotonically increasing 64-bit counter accessed via atomic add.
var rng uint64 = 1

// NextRandom returns a pseudo-random int in [0, value). It atomically increments
// a global counter and mixes the bits for distribution. No CAS, no spin — O(1).
func NextRandom(value int) int {
	r := atomic.AddUint64(&rng, 1) - 1 // unique monotonically increasing values
	// mix high-order bits into low-order bits so % on small ranges is uniform
	r ^= r >> 33
	r *= 0xff51afd7ed558ccd
	r ^= r >> 33
	return int(r % uint64(value))
}

// ThreadRNG is a per-goroutine LCG that avoids any synchronization.
type ThreadRNG struct{ state uint64 }

// NewThreadRNG creates an independent RNG seeded from the global counter so
// different goroutines never share the same initial state.
func NewThreadRNG() *ThreadRNG {
	seed := atomic.AddUint64(&rng, 1) - 1 // read-and-increment global counter
	if seed == 0 {
		seed = 1
	}
	return &ThreadRNG{state: seed}
}

// Next returns a random int in [0, value), mutating only the receiver.
func (r *ThreadRNG) Next(value int) int {
	r.state = r.state*25214903917 + 11
	return int(r.state % uint64(value))
}

// IndexPerThread divides dataSize elements into threadSize contiguous intervals.
// It returns a slice of length threadSize+1 where indexPerThread[i] is the start
// offset for goroutine i and indexPerThread[threadSize] equals dataSize.
func IndexPerThread(threadSize, dataSize int) []int {
	indexPerThread := make([]int, threadSize+1)
	indexPerThread[0] = 0
	indexPerThread[threadSize] = dataSize
	for i := 1; i < threadSize; i++ {
		indexPerThread[i] = indexPerThread[i-1] +
			int(math.Trunc(float64((dataSize+i)/threadSize)))
	}
	return indexPerThread
}
