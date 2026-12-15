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

package co

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestCooccurrence(t *testing.T) {
	pw, err := New(Increment)
	assert.NoError(t, err)
	assert.NoError(t, pw.Add(1, 2))
	assert.Equal(t, 1, len(pw.EncodedMatrix()))
}

func TestCooccurrenceWithInvalidCountType(t *testing.T) {
	_, err := New(CountType("invalid type"))
	assert.Error(t, err)
}

func TestCooccurrenceNewWithCapacity(t *testing.T) {
	capacity := 1000
	pw, err := NewWithCapacity(Increment, capacity)
	assert.NoError(t, err)

	// Add more entries than initial capacity to verify growth works.
	for i := 0; i < capacity+500; i++ {
		assert.NoError(t, pw.Add(i, i+1))
	}

	// Verify all pairs were recorded.
	m := pw.EncodedMatrix()
	assert.Equal(t, capacity+500, len(m))
}

func TestCooccurrenceMergeLocalWithCapacity(t *testing.T) {
	capacity := 100
	target, err := NewWithCapacity(Increment, capacity)
	assert.NoError(t, err)

	// Simulate local maps from workers.
	local1 := map[uint64]float64{1: 2.5, 2: 3.7}
	local2 := map[uint64]float64{2: 1.3, 3: 4.1}

	target.MergeLocal(local1)
	target.MergeLocal(local2)

	m := target.EncodedMatrix()
	assert.Equal(t, 2.5, m[1])
	assert.Equal(t, 5.0, m[2]) // 3.7 + 1.3
	assert.Equal(t, 4.1, m[3])
}
