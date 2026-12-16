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

package word2vec

import (
	"github.com/e-gun/wego/pkg/model/modelutil"
	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
)

// mod abstracts the training architecture so that Skip-gram and CBOW share
// the same training loop in the outer word2vec struct.
type mod interface {
	trainOne(
		doc []int,
		pos int,
		lr float64,
		param *matrix.Matrix,
		optimizer optimizer,
	)
}

// skipGram implements the Skip-gram architecture: for each target word it
// predicts every word in its context window independently.
type skipGram struct {
	pool   *modelutil.VectorPool
	window int
}

func newSkipGram(opts Options) mod {
	return &skipGram{
		pool:   modelutil.NewVectorPool(opts.Dim),
		window: opts.Window,
	}
}

func (mod *skipGram) trainOne(
	doc []int,
	pos int,
	lr float64,
	param *matrix.Matrix,
	optimizer optimizer,
) {
	tmp := mod.pool.Get()
	defer mod.pool.Put(tmp)
	del := modelutil.NextRandom(mod.window)
	for a := del; a < mod.window*2+1-del; a++ {
		if a == mod.window {
			continue
		}
		c := pos - mod.window + a
		if c < 0 || c >= len(doc) {
			continue
		}
		for i := 0; i < len(tmp); i++ {
			tmp[i] = 0
		}
		ctxID := doc[c]
		ctx := param.Slice(ctxID)
		optimizer.optim(doc[pos], lr, ctx, tmp)
		for i := 0; i < len(ctx); i++ {
			ctx[i] += tmp[i]
		}
	}
}

// cbow implements the Continuous Bag-of-Words architecture: it averages the
// context vectors within the window, then predicts the target word from that
// aggregate. This makes each update faster than Skip-gram but typically yields
// slightly less accurate embeddings for rare words.
type cbow struct {
	pool   *modelutil.VectorPool
	window int
}

func newCbow(opts Options) mod {
	pool := modelutil.NewVectorPool(opts.Dim)
	return &cbow{
		pool:   pool,
		window: opts.Window,
	}
}

func (cb *cbow) trainOne(
	doc []int,
	pos int,
	lr float64,
	param *matrix.Matrix,
	optimizer optimizer,
) {
	agg := cb.pool.Get()
	tmp := cb.pool.Get()
	defer func() {
		cb.pool.Put(agg)
		cb.pool.Put(tmp)
	}()

	for i := 0; i < len(agg); i++ {
		agg[i], tmp[i] = 0, 0
	}
	cb.dowith(doc, pos, param, agg, tmp, cb.aggregate)
	optimizer.optim(doc[pos], lr, agg, tmp)
	cb.dowith(doc, pos, param, agg, tmp, cb.update)
}

func (cb *cbow) dowith(
	doc []int,
	pos int,
	param *matrix.Matrix,
	agg, tmp []float32,
	fn func(ctx, agg, tmp []float32),
) {
	del := modelutil.NextRandom(cb.window)
	for a := del; a < cb.window*2+1-del; a++ {
		if a == cb.window {
			continue
		}
		c := pos - cb.window + a
		if c < 0 || c >= len(doc) {
			continue
		}
		ctxID := doc[c]
		ctx := param.Slice(ctxID)
		fn(ctx, agg, tmp)
	}
}

func (cb *cbow) aggregate(ctx, agg, _ []float32) {
	for i := 0; i < len(ctx); i++ {
		agg[i] += ctx[i]
	}
}

func (cb *cbow) update(ctx, _, tmp []float32) {
	for i := 0; i < len(ctx); i++ {
		ctx[i] += tmp[i]
	}
}
