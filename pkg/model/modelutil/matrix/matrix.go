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

// Package matrix provides a float32 matrix backed by a flat slice, with row-major
// layout and parallel initialization for large matrices. It is used throughout
// the model packages to store word vectors and optimizer state.
package matrix

import (
	"runtime"
	"sync"
)

const parallelInitThreshold = 100 // rows at which to use goroutines

// Matrix is a float32 matrix stored as a flat row-major slice.
// It supports efficient per-row access via Slice and parallel construction.
type Matrix struct {
	array []float32
	row   int
	col   int
}

// New creates a row × col matrix, initializing each row with fn(rowID, slice).
// When row exceeds parallelInitThreshold, initialization is split across
// runtime.NumCPU() goroutines for speed.
func New(row, col int, fn func(int, []float32)) *Matrix {
	mat := &Matrix{
		array: make([]float32, row*col),
		row:   row,
		col:   col,
	}

	if row < parallelInitThreshold {
		for i := 0; i < row; i++ {
			fn(i, mat.Slice(i))
		}
		return mat
	}

	workers := runtime.NumCPU()
	chunk := (row + workers - 1) / workers // rows per worker
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		start := w * chunk
		end := start + chunk
		if start >= row {
			wg.Done()
			continue
		}
		if end > row {
			end = row
		}
		go func(s, e int) {
			defer wg.Done()
			for i := s; i < e; i++ {
				fn(i, mat.Slice(i))
			}
		}(start, end)
	}
	wg.Wait()
	return mat
}

func (m *Matrix) startIndex(id int) int {
	return id * m.col
}

// Row returns the number of rows in the matrix.
func (m *Matrix) Row() int {
	return m.row
}

// Col returns the number of columns in the matrix.
func (m *Matrix) Col() int {
	return m.col
}

// Slice returns a slice representing the given row. The caller may modify it;
// changes are reflected directly in the backing array.
func (m *Matrix) Slice(id int) []float32 {
	start := m.startIndex(id)
	return m.array[start : start+m.col]
}
