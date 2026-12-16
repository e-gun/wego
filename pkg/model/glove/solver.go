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

// Package glove implements the GloVe (Global Vectors for Word Representation)
// algorithm. It factorizes a weighted co-occurrence matrix by minimizing the
// difference between dot products of word pairs and their logged co-occurrence
// counts, optionally with a bias term per word. Training uses either plain SGD
// or AdaGrad optimization.
package glove

import (
	"math"

	"github.com/e-gun/wego/pkg/corpus/dictionary"
	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
)

// solver defines the per-item training step for GloVe: given two word indices,
// the co-occurrence count and its weighting coefficient, it updates the parameter
// vectors in-place.
type solver interface {
	trainOne(l1, l2 int, param *matrix.Matrix, f, coef float64)
}

// stochastic implements plain SGD for the GloVe objective. Each update computes
// the residual (dot product + biases − log co-occurrence), scales it by a fixed
// learning rate and the weighting coefficient, then applies symmetric gradient
// descent to both word vectors.
type stochastic struct {
	initlr float64
}

func newStochastic(opts Options) solver {
	return &stochastic{
		initlr: opts.Initlr,
	}
}

func (sol *stochastic) trainOne(l1, l2 int, param *matrix.Matrix, f, coef float64) {
	v1, v2 := param.Slice(l1), param.Slice(l2)
	dim, diff := len(v1)-1, 0.
	for i := 0; i < dim; i++ {
		diff += float64(v1[i]) * float64(v2[i])
	}
	diff += float64(v1[dim]) + float64(v2[dim]) - f
	diff *= coef * sol.initlr
	for i := 0; i < dim; i++ {
		t1, t2 := diff*float64(v2[i]), diff*float64(v1[i])
		v1[i] -= float32(t1)
		v2[i] -= float32(t2)
	}
	v1[dim] -= float32(diff)
	v2[dim] -= float32(diff)
}

// adaGrad implements AdaGrad for the GloVe objective. It maintains a per-parameter
// accumulator of squared gradients (gradsq) and scales each update inversely by
// the square root of that accumulator, yielding smaller steps for frequently
// updated dimensions.
type adaGrad struct {
	initlr float64
	gradsq *matrix.Matrix
}

func newAdaGrad(dic *dictionary.Dictionary, opts Options) solver {
	dimAndBias := opts.Dim + 1
	return &adaGrad{
		initlr: opts.Initlr,
		gradsq: matrix.New(
			dic.Len()*2,
			dimAndBias,
			func(_ int, vec []float32) {
				for i := 0; i < dimAndBias; i++ {
					vec[i] = 1.
				}
			},
		),
	}
}

func (sol *adaGrad) trainOne(l1, l2 int, param *matrix.Matrix, f, coef float64) {
	v1, v2 := param.Slice(l1), param.Slice(l2)
	g1, g2 := sol.gradsq.Slice(l1), sol.gradsq.Slice(l2)
	dim, diff := len(v1)-1, 0.
	for i := 0; i < dim; i++ {
		diff += float64(v1[i]) * float64(v2[i])
	}
	diff += float64(v1[dim]) + float64(v2[dim]) - f
	diff *= coef * sol.initlr
	for i := 0; i < dim; i++ {
		t1, t2 := diff*float64(v2[i]), diff*float64(v1[i])
		g1[i] += float32(t1 * t1)
		g2[i] += float32(t2 * t2)
		ft1 := float64(t1) / math.Sqrt(float64(g1[i]))
		ft2 := float64(t2) / math.Sqrt(float64(g2[i]))
		v1[i] -= float32(ft1)
		v2[i] -= float32(ft2)
	}
	fd := diff / math.Sqrt(float64(g1[dim]))
	v1[dim] -= float32(fd)
	fd = diff / math.Sqrt(float64(g2[dim]))
	v2[dim] -= float32(fd)
	dsq := diff * diff
	g1[dim] += float32(dsq)
	g2[dim] += float32(dsq)
}
