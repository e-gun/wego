// Copyright © 2020 wego authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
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
	"fmt"
	"runtime"

	co "github.com/e-gun/wego/pkg/corpus/cooccurrence"
	"github.com/spf13/cobra"
)

// SolverType selects the optimization algorithm for training: Stochastic (SGD) or AdaGrad.
type SolverType = string

const (
	// Stochastic uses plain stochastic gradient descent with a fixed learning rate.
	Stochastic SolverType = "sgd"
	// AdaGrad adapts the learning rate per parameter based on the history of gradients,
	// typically converging more smoothly for sparse features.
	AdaGrad SolverType = "adagrad"
)

var (
	defaultAlpha              = 0.75
	defaultBatchSize          = 10000
	defaultCountType          = co.Increment
	defaultDim                = 10
	defaultDocInMemory        = false
	defaultGoroutines         = runtime.NumCPU()
	defaultInitlr             = 0.025
	defaultIter               = 15
	defaultLogBatch           = 100000
	defaultMaxCount           = -1
	defaultMinCount           = 5
	defaultSolverType         = Stochastic
	defaultSubsampleThreshold = 1.0e-3
	defaultToLower            = false
	defaultVerbose            = false
	defaultWindow             = 5
	defaultXmax               = 100
)

// Options holds all configurable parameters for a GloVe model.
type Options struct {
	Alpha              float64
	BatchSize          int
	CountType          co.CountType
	Dim                int
	DocInMemory        bool
	Goroutines         int
	Initlr             float64
	Iter               int
	LogBatch           int
	MaxCount           int
	MinCount           int
	SolverType         SolverType
	SubsampleThreshold float64
	ToLower            bool
	Verbose            bool
	Window             int
	Xmax               int
}

// DefaultOptions returns an Options struct with recommended defaults for GloVe training.
func DefaultOptions() Options {
	return Options{
		Alpha:              defaultAlpha,
		BatchSize:          defaultBatchSize,
		CountType:          defaultCountType,
		Dim:                defaultDim,
		DocInMemory:        defaultDocInMemory,
		Goroutines:         defaultGoroutines,
		Initlr:             defaultInitlr,
		Iter:               defaultIter,
		LogBatch:           defaultLogBatch,
		MaxCount:           defaultMaxCount,
		MinCount:           defaultMinCount,
		SolverType:         defaultSolverType,
		SubsampleThreshold: defaultSubsampleThreshold,
		ToLower:            defaultToLower,
		Verbose:            defaultVerbose,
		Window:             defaultWindow,
		Xmax:               defaultXmax,
	}
}

// LoadForCmd binds all GloVe options as flags on the given cobra command,
// writing parsed values into opts. It is intended for CLI applications.
func LoadForCmd(cmd *cobra.Command, opts *Options) {
	cmd.Flags().Float64Var(&opts.Alpha, "alpha", defaultAlpha, "exponent of weighting function")
	cmd.Flags().IntVar(&opts.BatchSize, "batch", defaultBatchSize, "batch size to train")
	cmd.Flags().StringVar(&opts.CountType, "cnt", defaultCountType, fmt.Sprintf("count type for co-occurrence words. One of %s|%s", co.Increment, co.Proximity))
	cmd.Flags().IntVarP(&opts.Dim, "dim", "d", defaultDim, "dimension for word vector")
	cmd.Flags().IntVar(&opts.Goroutines, "goroutines", defaultGoroutines, "number of goroutine")
	cmd.Flags().BoolVar(&opts.DocInMemory, "in-memory", defaultDocInMemory, "whether to store the doc in memory")
	cmd.Flags().Float64Var(&opts.Initlr, "initlr", defaultInitlr, "initial learning rate")
	cmd.Flags().IntVar(&opts.Iter, "iter", defaultIter, "number of iteration")
	cmd.Flags().IntVar(&opts.LogBatch, "log-batch", defaultLogBatch, "batch size to log for counting words")
	cmd.Flags().IntVar(&opts.MaxCount, "max-count", defaultMaxCount, "upper limit to filter words")
	cmd.Flags().IntVar(&opts.MinCount, "min-count", defaultMinCount, "lower limit to filter words")
	cmd.Flags().StringVar(&opts.SolverType, "solver", defaultSolverType, fmt.Sprintf("solver for GloVe objective. One of: %s|%s", Stochastic, AdaGrad))
	cmd.Flags().Float64Var(&opts.SubsampleThreshold, "threshold", defaultSubsampleThreshold, "threshold for subsampling")
	cmd.Flags().BoolVar(&opts.ToLower, "to-lower", defaultToLower, "whether the words on corpus convert to lowercase or not")
	cmd.Flags().BoolVar(&opts.Verbose, "verbose", defaultVerbose, "verbose mode")
	cmd.Flags().IntVarP(&opts.Window, "window", "w", defaultWindow, "context window size")
	cmd.Flags().IntVar(&opts.Xmax, "xmax", defaultXmax, "specifying cutoff in weighting function")
}

// ModelOption is a functional option for configuring a GloVe model.
type ModelOption func(*Options)

// Alpha sets the exponent of the weighting function (0 < alpha <= 1).
func Alpha(v float64) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Alpha = v
	})
}

// BatchSize sets the batch size for disk-backed corpus training.
func BatchSize(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.BatchSize = v
	})
}

// DocInMemory configures the model to load the entire corpus into memory
// before training, which is faster but requires more RAM.
func DocInMemory() ModelOption {
	return ModelOption(func(opts *Options) {
		opts.DocInMemory = true
	})
}

// Goroutines sets the number of parallel goroutines used during training.
func Goroutines(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Goroutines = v
	})
}

// Dim sets the embedding vector dimension.
func Dim(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Dim = v
	})
}

// Initlr sets the initial learning rate.
func Initlr(v float64) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Initlr = v
	})
}

// Iter sets the number of training epochs (passes over the corpus).
func Iter(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Iter = v
	})
}

// MaxCount sets the upper frequency threshold: words appearing more than this
// many times are excluded from the vocabulary. A value of -1 disables filtering.
func MaxCount(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.MaxCount = v
	})
}

// MinCount sets the lower frequency threshold: words appearing fewer than this
// many times are excluded from the vocabulary.
func MinCount(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.MinCount = v
	})
}

// Solver sets the optimization algorithm (Stochastic or AdaGrad).
func Solver(typ SolverType) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.SolverType = typ
	})
}

// SubsampleThreshold sets the threshold for subsampling frequent words.
func SubsampleThreshold(v float64) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.SubsampleThreshold = v
	})
}

// ToLower normalizes all tokens to lowercase during corpus loading.
func ToLower() ModelOption {
	return ModelOption(func(opts *Options) {
		opts.ToLower = true
	})
}

// Verbose enables detailed progress output during training.
func Verbose() ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Verbose = true
	})
}

// Window sets the context window size (number of words on each side of the target).
func Window(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Window = v
	})
}

// Xmax sets the cutoff value in the GloVe weighting function. Co-occurrence
// counts above xmax are capped to reduce the influence of very frequent pairs.
func Xmax(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.Xmax = v
	})
}
