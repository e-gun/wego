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

package modelutil

import "sync"

// VectorPool pools fixed-length float32 slices to avoid repeated heap allocations
// during training.  Modern Go (1.21+) keeps pooled items in per-P local storage,
// so Get/Put have near-zero overhead when an item is available locally.
type VectorPool struct {
	p sync.Pool
}

// NewVectorPool creates a pool that produces slices of length dim.
func NewVectorPool(dim int) *VectorPool {
	return &VectorPool{
		p: sync.Pool{
			New: func() interface{} { return make([]float32, dim) },
		},
	}
}

// Get returns a []float32 of the pooled dimension. Callers must zero it before use
// (pool reuse means previous values may still be present).
func (vp *VectorPool) Get() []float32 {
	return vp.p.Get().([]float32)
}

// Put returns a slice to the pool for later reuse.
func (vp *VectorPool) Put(v []float32) {
	vp.p.Put(v)
}
