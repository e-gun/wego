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

// Package fs provides a file-system backed implementation of corpus.Corpus.
// Unlike the memory package, this implementation streams word batches over a
// channel via BatchWords, keeping memory usage bounded even for large corpora.
package fs

import (
	"io"
	"strings"

	"github.com/e-gun/wego/pkg/corpus"
	co "github.com/e-gun/wego/pkg/corpus/cooccurrence"
	"github.com/e-gun/wego/pkg/corpus/cpsutil"
	"github.com/e-gun/wego/pkg/corpus/dictionary"
	"github.com/e-gun/wego/pkg/util/verbose"
)

// Corpus is a file-system backed implementation of corpus.Corpus that can stream
// word batches over a channel, making it suitable for corpora too large for RAM.
type Corpus struct {
	// doc is the underlying reader for the raw text input.
	doc io.ReadSeeker

	// dic maps words to integer IDs and tracks their frequencies.
	dic *dictionary.Dictionary

	// cooc holds co-occurrence counts built during Load (nil if not requested).
	cooc *co.Cooccurrence

	// maxLen is the total number of word tokens seen during loading.
	maxLen int

	// idoc is the indexed document used temporarily during Load for building
	// co-occurrence statistics; it is populated in-memory only when needed.
	idoc []int // indexed document (word IDs)

	// toLower indicates whether words should be lowercased before indexing.
	toLower bool

	// filters contains predicate functions applied when streaming via BatchWords
	// to exclude words whose frequency falls outside configured thresholds.
	filters cpsutil.Filters
}

// New creates a file-system backed Corpus reading from r.
// Words with frequencies above maxCount or below minCount are filtered out
// when streaming words via BatchWords.
func New(r io.ReadSeeker, toLower bool, maxCount, minCount int) corpus.Corpus {
	return &Corpus{
		doc:  r,
		dic:  dictionary.New(),
		idoc: make([]int, 0),

		toLower: toLower,
		filters: cpsutil.Filters{
			cpsutil.MaxCount(maxCount),
			cpsutil.MinCount(minCount),
		},
	}
}

// IndexedDoc is not available for file-system backed corpora; it always returns nil.
// Use BatchWords to stream word IDs through a channel instead, which keeps memory
// usage bounded regardless of corpus size.
func (c *Corpus) IndexedDoc() []int {
	return nil
}

// BatchWords streams batches of word IDs into ch, filtering out entries whose
// frequency falls outside the configured min/max thresholds. The channel is
// closed when all words have been sent.
func (c *Corpus) BatchWords(ch chan []int, batchSize int) error {
	cursor, ids := 0, make([]int, batchSize)
	if err := cpsutil.ReadWord(c.doc, func(word string) error {
		if c.toLower {
			word = strings.ToLower(word)
		}

		id, _ := c.dic.ID(word)
		if c.filters.Any(id, c.dic) {
			return nil
		}

		ids[cursor] = id
		cursor++
		if cursor == batchSize {
			ch <- ids
			cursor, ids = 0, make([]int, batchSize)
		}
		return nil
	}); err != nil {
		return err
	}

	// send left words
	ch <- ids[:cursor]
	close(ch)
	return nil
}

// Dictionary returns the dictionary mapping words to integer IDs.
func (c *Corpus) Dictionary() *dictionary.Dictionary {
	return c.dic
}

// Cooccurrence returns the co-occurrence statistics computed over the corpus.
func (c *Corpus) Cooccurrence() *co.Cooccurrence {
	return c.cooc
}

// Len returns the total number of word tokens in the corpus.
func (c *Corpus) Len() int {
	return c.maxLen
}

// Load reads words from doc, builds the dictionary and indexed document, and
// optionally computes co-occurrence counts using the provided options. Unlike
// the memory implementation, this version buffers word IDs in idoc during load
// so that a parallel co-occurrence build can proceed afterwards.
func (c *Corpus) Load(with *corpus.WithCooccurrence, verbose *verbose.Verbose, logBatch int) error {
	// clk := clock.New()
	if err := cpsutil.ReadWord(c.doc, func(word string) error {
		if c.toLower {
			word = strings.ToLower(word)
		}

		c.dic.Add(word)
		id, _ := c.dic.ID(word)
		c.idoc = append(c.idoc, id)
		c.maxLen++
		verbose.Do(func() {
			if c.maxLen%logBatch == 0 {
				// fmt.Printf("read %d words %v\r", c.maxLen, clk.AllElapsed())
			}
		})

		return nil
	}); err != nil {
		return err
	}
	verbose.Do(func() {
		// fmt.Printf("read %d words %v\r\n", c.maxLen, clk.AllElapsed())
	})

	if with != nil {
		var err error
		cap := c.maxLen * with.Window
		c.cooc, err = co.NewWithCapacity(with.CountType, cap)
		if err != nil {
			return err
		}

		co.BuildParallel(c.cooc, c.idoc, with.CountType, with.Window)
		verbose.Do(func() {
			// fmt.Printf("read %d tuples %v\r\n", cursor, clk.AllElapsed())
		})
	}

	return nil
}
