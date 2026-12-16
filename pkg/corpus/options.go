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

// Package corpus defines the Corpus interface used throughout the word-embedding pipeline.
// Implementations load text from a source, build a dictionary, compute co-occurrence
// statistics, and present the indexed document as a sequence of integer word IDs.
package corpus

import (
	"github.com/spf13/cobra"
)

const (
	// defaultDocInMemory is the default value for Options.DocInMemory.
	defaultDocInMemory = false

	// defaultToLower is the default value for Options.ToLower.
	defaultToLower = false
)

// Options holds configuration for loading a corpus.
type Options struct {
	// DocInMemory indicates whether the document should be fully buffered in memory.
	// When false, implementations may stream words from disk instead.
	DocInMemory bool

	// ToLower indicates whether words should be lowercased during loading.
	ToLower bool
}

// DefaultOptions returns an Options value with all fields set to their defaults.
func DefaultOptions() Options {
	return Options{
		DocInMemory: defaultDocInMemory,
		ToLower:     defaultToLower,
	}
}

// LoadForCmd populates opts from command-line flags bound to cmd.
func LoadForCmd(cmd *cobra.Command, opts *Options) {
	cmd.Flags().BoolVar(&opts.DocInMemory, "in-memory", defaultDocInMemory, "whether to store the doc in memory")
	cmd.Flags().BoolVar(&opts.ToLower, "lower", defaultToLower, "whether the words on corpus convert to lowercase or not")
}
