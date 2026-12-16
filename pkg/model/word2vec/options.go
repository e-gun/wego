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

// Package word2vec implements the Word2Vec algorithm for learning word embeddings.
// It supports both Skip-gram and CBOW model types with Negative Sampling and
// Hierarchical Softmax optimizers. Training is parallelized across goroutines
// with adaptive learning-rate decay.
package word2vec

import (
	"fmt"
	"runtime"

	"github.com/spf13/cobra"
)

// ModelType selects the training architecture: Cbow or SkipGram.
type ModelType = string

const (
	// Cbow trains a Continuous Bag-of-Words model that predicts a target word
	// from its surrounding context window.
	Cbow ModelType = "cbow"
	// SkipGram trains a Skip-gram model that predicts context words from a
	// given target word, producing better embeddings for rare words.
	SkipGram ModelType = "skipgram"
)

// OptimizerType selects the optimization strategy: NegativeSampling or HierarchicalSoftmax.
type OptimizerType = string

const (
	// NegativeSampling trains by contrasting the true context word against a few
	// randomly sampled negative examples, typically faster for large vocabularies.
	NegativeSampling OptimizerType = "ns"
	// HierarchicalSoftmax uses a Huffman tree over the vocabulary to reduce
	// softmax computation from O(V) to O(log V).
	HierarchicalSoftmax OptimizerType = "hs"
)

var (
	defaultBatchSize          = 10000
	defaultDim                = 10
	defaultDocInMemory        = false
	defaultGoroutines         = runtime.NumCPU()
	defaultInitlr             = 0.025
	defaultIter               = 15
	defaultLogBatch           = 100000
	defaultMaxCount           = -1
	defaultMaxDepth           = 100
	defaultMinCount           = 5
	defaultMinLR              = defaultInitlr * 1.0e-4
	defaultModelType          = Cbow
	defaultNegativeSampleSize = 5
	defaultOptimizerType      = NegativeSampling
	defaultSubsampleThreshold = 1.0e-3
	defaultToLower            = false
	defaultUpdateLRBatch      = 100000
	defaultVerbose            = false
	defaultWindow             = 5
)

// Options holds all configurable parameters for a Word2Vec model.
type Options struct {
	BatchSize          int
	Dim                int
	DocInMemory        bool
	Goroutines         int
	Initlr             float64
	Iter               int
	LogBatch           int
	MaxCount           int
	MaxDepth           int
	MinCount           int
	MinLR              float64
	ModelType          ModelType
	NegativeSampleSize int
	OptimizerType      OptimizerType
	SubsampleThreshold float64
	ToLower            bool
	UpdateLRBatch      int
	Verbose            bool
	Window             int
}

// DefaultOptions returns an Options struct with recommended defaults.
func DefaultOptions() Options {
	return Options{
		BatchSize:          defaultBatchSize,
		Dim:                defaultDim,
		DocInMemory:        defaultDocInMemory,
		Goroutines:         defaultGoroutines,
		Initlr:             defaultInitlr,
		Iter:               defaultIter,
		LogBatch:           defaultLogBatch,
		MaxCount:           defaultMaxCount,
		MaxDepth:           defaultMaxDepth,
		MinCount:           defaultMinCount,
		MinLR:              defaultMinLR,
		ModelType:          defaultModelType,
		NegativeSampleSize: defaultNegativeSampleSize,
		OptimizerType:      defaultOptimizerType,
		SubsampleThreshold: defaultSubsampleThreshold,
		ToLower:            defaultToLower,
		UpdateLRBatch:      defaultUpdateLRBatch,
		Verbose:            defaultVerbose,
		Window:             defaultWindow,
	}
}

// LoadForCmd binds all Word2Vec options as flags on the given cobra command,
// writing parsed values into opts. It is intended for CLI applications.
func LoadForCmd(cmd *cobra.Command, opts *Options) {
	cmd.Flags().IntVar(&opts.BatchSize, "batch", defaultBatchSize, "batch size to train")
	cmd.Flags().IntVarP(&opts.Dim, "dim", "d", defaultDim, "dimension for word vector")
	cmd.Flags().IntVar(&opts.Goroutines, "goroutines", defaultGoroutines, "number of goroutine")
	cmd.Flags().BoolVar(&opts.DocInMemory, "in-memory", defaultDocInMemory, "whether to store the doc in memory")
	cmd.Flags().Float64Var(&opts.Initlr, "initlr", defaultInitlr, "initial learning rate")
	cmd.Flags().IntVar(&opts.Iter, "iter", defaultIter, "number of iteration")
	cmd.Flags().IntVar(&opts.LogBatch, "log-batch", defaultLogBatch, "batch size to log for counting words")
	cmd.Flags().IntVar(&opts.MaxCount, "max-count", defaultMaxCount, "upper limit to filter words")
	cmd.Flags().IntVar(&opts.MaxDepth, "max-depth", defaultMaxDepth, "times to track huffman tree, max-depth=0 means to track full path from root to word (for hierarchical softmax only)")
	cmd.Flags().IntVar(&opts.MinCount, "min-count", defaultMinCount, "lower limit to filter words")
	cmd.Flags().Float64Var(&opts.MinLR, "min-lr", defaultMinLR, "lower limit of learning rate")
	cmd.Flags().StringVar(&opts.ModelType, "model", defaultModelType, fmt.Sprintf("which model does it use? one of: %s|%s", Cbow, SkipGram))
	cmd.Flags().IntVar(&opts.NegativeSampleSize, "sample", defaultNegativeSampleSize, "negative sample size(for negative sampling only)")
	cmd.Flags().StringVar(&opts.OptimizerType, "optimizer", defaultOptimizerType, fmt.Sprintf("which optimizer does it use? one of: %s|%s", HierarchicalSoftmax, NegativeSampling))
	cmd.Flags().Float64Var(&opts.SubsampleThreshold, "threshold", defaultSubsampleThreshold, "threshold for subsampling")
	cmd.Flags().BoolVar(&opts.ToLower, "to-lower", defaultToLower, "whether the words on corpus convert to lowercase or not")
	cmd.Flags().IntVar(&opts.UpdateLRBatch, "update-lr-batch", defaultUpdateLRBatch, "batch size to update learning rate")
	cmd.Flags().BoolVar(&opts.Verbose, "verbose", defaultVerbose, "verbose mode")
	cmd.Flags().IntVarP(&opts.Window, "window", "w", defaultWindow, "context window size")
}

// ModelOption is a functional option for configuring a Word2Vec model.
type ModelOption func(*Options)

// BatchSize sets the batch size for disk-backed (non-memory) corpus training.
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

// Initlr sets the initial learning rate at the start of training.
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

// LogBatch sets the interval (in words) at which progress is logged.
func LogBatch(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.LogBatch = v
	})
}

// MaxCount sets the upper frequency threshold: words appearing more than this
// many times are excluded from the vocabulary. A value of -1 disables filtering.
func MaxCount(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.MaxCount = v
	})
}

// MaxDepth limits the number of nodes traversed in the Huffman tree per update
// for Hierarchical Softmax. A value of 0 means traverse the full root-to-leaf path.
func MaxDepth(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.MaxDepth = v
	})
}

// MinCount sets the lower frequency threshold: words appearing fewer than this
// many times are excluded from the vocabulary.
func MinCount(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.MinCount = v
	})
}

// MinLR sets the floor for the learning rate during decay.
func MinLR(v float64) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.MinLR = v
	})
}

// Model sets the training architecture (Cbow or SkipGram).
func Model(typ ModelType) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.ModelType = typ
	})
}

// NegativeSampleSize sets the number of negative samples drawn per positive
// example when using the Negative Sampling optimizer.
func NegativeSampleSize(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.NegativeSampleSize = v
	})
}

// Optimizer sets the optimization strategy (NegativeSampling or HierarchicalSoftmax).
func Optimizer(typ OptimizerType) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.OptimizerType = typ
	})
}

// SubsampleThreshold sets the threshold for subsampling frequent words.
// Words with frequency above this value may be randomly dropped during training
// to reduce bias toward common tokens.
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

// UpdateLRBatch sets the interval (in words) at which the learning rate is updated.
func UpdateLRBatch(v int) ModelOption {
	return ModelOption(func(opts *Options) {
		opts.UpdateLRBatch = v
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
