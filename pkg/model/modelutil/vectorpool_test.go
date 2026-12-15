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

package modelutil_test

import (
	"sync"
	"testing"

	"github.com/e-gun/wego/pkg/model/modelutil"
)

func TestVectorPool(t *testing.T) {
	pool := modelutil.NewVectorPool(128)

	v1 := pool.Get()
	if len(v1) != 128 || cap(v1) < 128 {
		t.Fatalf("expected dim 128, got len=%d cap=%d", len(v1), cap(v1))
	}
	pool.Put(v1)

	// Verify repeated Get/Put works correctly.
	for i := 0; i < 5; i++ {
		v := pool.Get()
		if len(v) != 128 || cap(v) < 128 {
			t.Fatalf("iteration %d: expected dim 128, got len=%d cap=%d", i, len(v), cap(v))
		}
		pool.Put(v)
	}
}

func TestVectorPoolConcurrent(t *testing.T) {
	pool := modelutil.NewVectorPool(64)
	var wg sync.WaitGroup

	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				v := pool.Get()
				for j := range v {
					v[j] = float32(j)
				}
				pool.Put(v)
			}
		}()
	}

	wg.Wait()
}

func TestVectorPoolGrowth(t *testing.T) {
	pool := modelutil.NewVectorPool(16)

	// Get more vectors than ever returned — pool grows on demand.
	var hs [][]float32
	for i := 0; i < 10; i++ {
		hs = append(hs, pool.Get())
	}
	if len(hs) != 10 {
		t.Fatal("should get 10 vectors")
	}
	for _, h := range hs {
		pool.Put(h)
	}
}
