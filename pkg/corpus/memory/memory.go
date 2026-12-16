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

// Package memory provides an in-memory implementation of corpus.Corpus.
// The entire document is buffered as a slice of word IDs, making it suitable for
// corpora that fit comfortably in RAM.
package memory

import (
	"io"
	"strings"

	"github.com/e-gun/wego/pkg/corpus"
	co "github.com/e-gun/wego/pkg/corpus/cooccurrence"
	"github.com/e-gun/wego/pkg/corpus/cpsutil"
	"github.com/e-gun/wego/pkg/corpus/dictionary"
	"github.com/e-gun/wego/pkg/util/verbose"
)

// Corpus is an in-memory implementation of corpus.Corpus that buffers the full
// indexed document (word IDs) in a slice after loading.
type Corpus struct {
	// doc is the underlying reader for the raw text input.
	doc io.ReadSeeker

	// dic maps words to integer IDs and tracks their frequencies.
	dic *dictionary.Dictionary

	// cooc holds co-occurrence counts built during Load (nil if not requested).
	cooc *co.Cooccurrence

	// maxLen is the total number of word tokens seen during loading.
	maxLen int

	// idoc is the buffered indexed document: one integer per token, in order.
	idoc []int

	// toLower indicates whether words should be lowercased before indexing.
	toLower bool

	// filters contains predicate functions applied when retrieving IndexedDoc()
	// to exclude words whose frequency falls outside configured thresholds.
	filters cpsutil.Filters
}

// New creates an in-memory Corpus reading from doc.
// Words with frequencies above maxCount or below minCount are filtered out
// when the indexed document is retrieved via IndexedDoc().
func New(doc io.ReadSeeker, toLower bool, maxCount, minCount int) corpus.Corpus {
	return &Corpus{
		doc:  doc,
		dic:  dictionary.New(),
		idoc: make([]int, 0),

		toLower: toLower,
		filters: cpsutil.Filters{
			cpsutil.MaxCount(maxCount),
			cpsutil.MinCount(minCount),
		},
	}
}

// IndexedDoc returns the buffered word IDs with filtered entries removed.
func (c *Corpus) IndexedDoc() []int {
	var res []int
	for _, id := range c.idoc {
		if c.filters.Any(id, c.dic) {
			continue
		}
		res = append(res, id)
	}
	return res
}

// BatchWords is a no-op for in-memory corpora since the full document is already buffered.
func (c *Corpus) BatchWords(chan []int, int) error {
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

// Load reads words from doc, builds the dictionary, and optionally computes
// co-occurrence counts using the provided options. If with is non-nil, a
// parallel co-occurrence build is triggered after all words are read.
func (c *Corpus) Load(with *corpus.WithCooccurrence, verbose *verbose.Verbose, logBatch int) error {
	// clk := clock.New()
	if err := cpsutil.ReadWord(c.doc, func(word string) error {
		if c.toLower {
			word = strings.ToLower(word)
		}

		c.dic.Add(word)
		id, _ := c.dic.ID(word)
		c.maxLen++
		c.idoc = append(c.idoc, id)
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

	// clk = clock.New()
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
