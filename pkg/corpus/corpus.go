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
	co "github.com/e-gun/wego/pkg/corpus/cooccurrence"
	"github.com/e-gun/wego/pkg/corpus/dictionary"
	"github.com/e-gun/wego/pkg/util/verbose"
)

// Corpus is a text corpus that provides indexed documents, a dictionary, and
// co-occurrence statistics for training word embeddings.
type Corpus interface {
	// IndexedDoc returns the document as a slice of integer word IDs with filtered words removed.
	IndexedDoc() []int

	// BatchWords streams batches of word IDs into the given channel.
	// It returns nil when streaming is complete. Implementations that buffer the
	// entire document in memory may return early.
	BatchWords(chan []int, int) error

	// Dictionary returns the dictionary mapping words to integer IDs.
	Dictionary() *dictionary.Dictionary

	// Cooccurrence returns the co-occurrence statistics computed over the corpus.
	Cooccurrence() *co.Cooccurrence

	// Len returns the total number of word tokens in the corpus.
	Len() int

	// Load reads words from the source, builds the dictionary, and optionally
	// computes co-occurrence counts using the provided options.
	// The verbose logger is used to report progress, and logBatch controls the
	// frequency of progress messages (one per logBatch words).
	Load(*WithCooccurrence, *verbose.Verbose, int) error
}

// WithCooccurrence holds the configuration for computing co-occurrence counts.
type WithCooccurrence struct {
	// CountType determines how co-occurrence values are weighted (e.g. "inc" for
	// simple increment or "prox" for distance-weighted counting).
	CountType co.CountType

	// Window is the context window size used when collecting co-occurring word pairs.
	Window int
}
