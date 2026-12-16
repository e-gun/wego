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

package console

import (
	"github.com/pkg/errors"
)

// Operator is a binary function applied element-wise to pairs of float32 values
// during vector arithmetic in the interactive console.
type Operator func(float32, float32) float32

// elementWise applies an Operator to each corresponding pair of elements in two
// equally-sized vectors and returns the result as a new slice.
func elementWise(v1, v2 []float32, op Operator) ([]float32, error) {
	if len(v1) != len(v2) {
		return nil, errors.Errorf("Both lengths of vector must be the same, got %d and %d", len(v1), len(v2))
	}
	v := make([]float32, len(v1))
	for i := 0; i < len(v1); i++ {
		v[i] = op(v1[i], v2[i])
	}
	return v, nil
}

func add(v1, v2 []float32) ([]float32, error) {
	return elementWise(v1, v2, addOp())
}

func addOp() Operator {
	return Operator(func(x, y float32) float32 {
		return x + y
	})
}

func sub(v1, v2 []float32) ([]float32, error) {
	return elementWise(v1, v2, subOp())
}

func subOp() Operator {
	return Operator(func(x, y float32) float32 {
		return x - y
	})
}
