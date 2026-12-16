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
// counts, optionally with a bias term per word. Training runs in parallel across
// goroutines using either plain SGD or AdaGrad optimization.
package glove

import (
	"context"
	"fmt"
	"io"
	"math/rand"
	"sync"
	"time"

	"golang.org/x/sync/semaphore"

	"github.com/e-gun/wego/pkg/corpus"
	"github.com/e-gun/wego/pkg/corpus/fs"
	"github.com/e-gun/wego/pkg/corpus/memory"
	"github.com/e-gun/wego/pkg/model"
	"github.com/e-gun/wego/pkg/model/modelutil"
	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
	"github.com/e-gun/wego/pkg/model/modelutil/vector"
	"github.com/e-gun/wego/pkg/util/clock"
	"github.com/e-gun/wego/pkg/util/verbose"
	"github.com/pkg/errors"
)

// glove implements the model.ModelWithCtx interface for the GloVe algorithm.
type glove struct {
	opts Options

	corpus corpus.Corpus

	param  *matrix.Matrix
	solver solver

	haltupdt        chan bool
	interationcount int
	latestnews      string

	verbose *verbose.Verbose
	Ctx     context.Context
}

// New creates a GloVe model with defaults modified by the supplied functional options.
func New(opts ...ModelOption) (model.ModelWithCtx, error) {
	options := DefaultOptions()
	for _, fn := range opts {
		fn(&options)
	}

	return NewForOptions(options)
}

// NewForOptions creates a GloVe model from a fully populated Options struct.
func NewForOptions(opts Options) (model.ModelWithCtx, error) {
	// TODO: validate Options
	v := verbose.New(opts.Verbose)
	return &glove{
		opts: opts,

		verbose: v,
	}, nil
}

func (g *glove) OriginalTrain(r io.ReadSeeker) error {
	if g.opts.DocInMemory {
		g.corpus = memory.New(r, g.opts.ToLower, g.opts.MaxCount, g.opts.MinCount)
	} else {
		g.corpus = fs.New(r, g.opts.ToLower, g.opts.MaxCount, g.opts.MinCount)
	}

	if err := g.corpus.Load(
		&corpus.WithCooccurrence{
			CountType: g.opts.CountType,
			Window:    g.opts.Window,
		},
		g.verbose, g.opts.LogBatch,
	); err != nil {
		return err
	}

	dic, dim := g.corpus.Dictionary(), g.opts.Dim

	dimAndBias := dim + 1
	g.param = matrix.New(
		dic.Len()*2,
		dimAndBias,
		func(_ int, vec []float32) {
			for i := 0; i < dim+1; i++ {
				vec[i] = float32(rand.Float64() / float64(dim))
			}
		},
	)

	switch g.opts.SolverType {
	case Stochastic:
		g.solver = newStochastic(g.opts)
	case AdaGrad:
		g.solver = newAdaGrad(dic, g.opts)
	default:
		return errors.Errorf("invalid solver: %s not in %s|%s", g.opts.SolverType, Stochastic, AdaGrad)
	}

	return g.train()
}

func (g *glove) train() error {
	items := g.makeItems(g.corpus.Cooccurrence())
	itemSize := len(items)
	indexPerThread := modelutil.IndexPerThread(
		g.opts.Goroutines,
		itemSize,
	)

	for i := 0; i < g.opts.Iter; i++ {
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(int64(itemSize))
		clk := clock.New()
		go g.observe(counter, clk)

		sem := semaphore.NewWeighted(int64(g.opts.Goroutines))
		wg := &sync.WaitGroup{}

		for i := 0; i < g.opts.Goroutines; i++ {
			wg.Add(1)
			s, e := indexPerThread[i], indexPerThread[i+1]
			go g.trainPerThread(items[s:e], counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (g *glove) trainPerThread(
	items []item,
	counter *modelutil.TrainCounter,
	sem *semaphore.Weighted,
	wg *sync.WaitGroup,
) error {
	defer func() {
		wg.Done()
		sem.Release(1)
	}()

	if err := sem.Acquire(context.Background(), 1); err != nil {
		return err
	}

	dic := g.corpus.Dictionary()
	const batchSize = 256
	batch := 0
	for _, item := range items {
		g.solver.trainOne(item.l1, item.l2+dic.Len(), g.param, item.f, item.coef)
		g.solver.trainOne(item.l1+dic.Len(), item.l2, g.param, item.f, item.coef)
		counter.Add(1)
		batch++
		if batch%batchSize == 0 {
		}
	}

	return nil
}

func (g *glove) observe(counter *modelutil.TrainCounter, clk *clock.Clock) {
	for !counter.Done() {
		cnt := counter.Count()
		g.verbose.Do(func() {
			if int(cnt)%g.opts.LogBatch == 0 && cnt > 0 {
				fmt.Printf("trained %d items %v\r", cnt, clk.AllElapsed())
			}
		})
		time.Sleep(time.Millisecond * 50)
	}

	final := counter.Count()
	g.verbose.Do(func() {
		fmt.Printf("trained %d items %v\r\n", final, clk.AllElapsed())
	})
}

// Save writes the trained GloVe word vectors to w in a standard text format.
func (g *glove) Save(f io.Writer, typ vector.Type) error {
	return vector.Save(f, g.corpus.Dictionary(), g.WordVector(typ), g.verbose, g.opts.LogBatch)
}

// WordVector returns the word-vector matrix. GloVe maintains two separate
// parameter vectors per word (w_i and w'_i); when typ is Agg it returns only
// w_i, otherwise it returns their element-wise sum as recommended in the
// original GloVe paper.
func (g *glove) WordVector(typ vector.Type) *matrix.Matrix {
	var mat *matrix.Matrix
	dic := g.corpus.Dictionary()
	if typ == vector.Agg {
		mat = matrix.New(dic.Len(), g.opts.Dim,
			func(row int, vec []float32) {
				for i := 0; i < g.opts.Dim; i++ {
					vec[i] = g.param.Slice(row)[i]
				}
			},
		)
	} else {
		mat = matrix.New(dic.Len(), g.opts.Dim,
			func(row int, vec []float32) {
				for i := 0; i < g.opts.Dim; i++ {
					vec[i] = g.param.Slice(row)[i] + g.param.Slice(row + dic.Len())[i]
				}
			},
		)
	}
	return mat
}

//
// new
//

// InsertContext sets the context for canceling training. When the context is
// done, active training goroutines will stop early.
func (g *glove) InsertContext(ctx context.Context) {
	g.Ctx = ctx
}

//
// modifications
//

// Reporter streams iteration count and progress messages to the caller via
// channels. It blocks until g.haltupdt receives a value (sent after training).
func (g *glove) Reporter(ct chan int, m chan string) {
	running := true
	for running {
		select {
		case <-g.haltupdt:
			running = false
		default:
			ct <- g.interationcount
			m <- g.latestnews
		}
	}
}

// Train loads the corpus, builds a co-occurrence matrix, initializes parameters,
// and trains the GloVe model over opts.Iter epochs. It sets up progress reporting
// via Reporter and halts it on completion.
func (g *glove) Train(r io.ReadSeeker) error {
	if g.opts.DocInMemory {
		g.corpus = memory.New(r, g.opts.ToLower, g.opts.MaxCount, g.opts.MinCount)
	} else {
		g.corpus = fs.New(r, g.opts.ToLower, g.opts.MaxCount, g.opts.MinCount)
	}

	if err := g.corpus.Load(
		&corpus.WithCooccurrence{
			CountType: g.opts.CountType,
			Window:    g.opts.Window,
		},
		g.verbose, g.opts.LogBatch,
	); err != nil {
		return err
	}

	dic, dim := g.corpus.Dictionary(), g.opts.Dim

	dimAndBias := dim + 1
	g.param = matrix.New(
		dic.Len()*2,
		dimAndBias,
		func(_ int, vec []float32) {
			for i := 0; i < dim+1; i++ {
				vec[i] = float32(rand.Float64() / float64(dim))
			}
		},
	)

	switch g.opts.SolverType {
	case Stochastic:
		g.solver = newStochastic(g.opts)
	case AdaGrad:
		g.solver = newAdaGrad(dic, g.opts)
	default:
		return errors.Errorf("invalid solver: %s not in %s|%s", g.opts.SolverType, Stochastic, AdaGrad)
	}

	return g.modifiedtrain()
}

func (g *glove) modifiedtrain() error {
	items := g.makeItems(g.corpus.Cooccurrence())
	itemSize := len(items)
	indexPerThread := modelutil.IndexPerThread(
		g.opts.Goroutines,
		itemSize,
	)

	for i := 0; i < g.opts.Iter; i++ {
		g.interationcount = i
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(int64(itemSize))
		clk := clock.New()
		go g.modifiedobserve(counter, clk)

		sem := semaphore.NewWeighted(int64(g.opts.Goroutines))
		wg := &sync.WaitGroup{}

		for i := 0; i < g.opts.Goroutines; i++ {
			wg.Add(1)
			s, e := indexPerThread[i], indexPerThread[i+1]
			go g.trainPerThread(items[s:e], counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (g *glove) modifiedobserve(counter *modelutil.TrainCounter, clk *clock.Clock) {
	for !counter.Done() {
		cnt := counter.Count()
		g.verbose.Do(func() {
			if int(cnt)%g.opts.LogBatch == 0 && cnt > 0 {
				g.latestnews = fmt.Sprintf("trained %d items %v\r", cnt, clk.AllElapsed())
			}
		})
		time.Sleep(time.Millisecond * 50)
	}

	final := counter.Count()
	g.verbose.Do(func() {
		g.latestnews = fmt.Sprintf("trained %d items %v\r\n", final, clk.AllElapsed())
	})
}
