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

// Package search provides nearest-neighbor lookup over a collection of word
// embeddings using cosine similarity as the distance metric.
package search

import (
	"fmt"
	"log"
	"os"

	"github.com/olekukonko/tablewriter"
	"github.com/pkg/errors"

	"github.com/e-gun/wego/pkg/embedding"
	"github.com/e-gun/wego/pkg/embedding/embutil"
	"github.com/e-gun/wego/pkg/search/searchutil"
)

// Neighbor holds a result from a nearest-neighbor search: the matched word,
// its rank among top-K results, and its cosine similarity score.
type Neighbor struct {
	Word       string
	Rank       uint
	Similarity float64
}

// Neighbors is an ordered collection of Neighbor results.
type Neighbors []Neighbor

// Describe prints the neighbors as a formatted table with Rank, Word, and
// Similarity columns to standard output.
func (neighbors Neighbors) Describe() {
	table := make([][]string, len(neighbors))
	for i, n := range neighbors {
		table[i] = []string{
			fmt.Sprintf("%d", n.Rank),
			n.Word,
			fmt.Sprintf("%f", n.Similarity),
		}
	}

	writer := tablewriter.NewWriter(os.Stdout)
	defer func(writer *tablewriter.Table) {
		err := writer.Close()
		if err != nil {
			log.Fatal(err)
		}
	}(writer)
	writer.Header([]string{"Rank", "Word", "Similarity"})
	// writer.SetBorder(false)
	writer.Bulk(table)
	writer.Render()
}

// Searcher holds a collection of embeddings and supports nearest-neighbor
// queries against it.
type Searcher struct {
	Items embedding.Embeddings
}

// New creates a Searcher from the supplied embeddings after validating them.
func New(embs ...embedding.Embedding) (*Searcher, error) {
	if err := embedding.Embeddings(embs).Validate(); err != nil {
		return nil, err
	}
	return &Searcher{
		Items: embs,
	}, nil
}

// SearchInternal looks up the query word within the searcher's own embeddings
// and returns the top-K nearest neighbors excluding the query word itself.
func (s *Searcher) SearchInternal(word string, k int) (Neighbors, error) {
	var q embedding.Embedding
	for _, item := range s.Items {
		if item.Word == word {
			q = item
			break
		}
	}
	if q.Word == "" {
		return nil, errors.Errorf("%s is not found in searcher", word)
	}

	neighbors, err := s.Search(q, k, word)
	if err != nil {
		return nil, err
	}
	return neighbors, nil
}

// SearchVector searches for the top-K nearest neighbors to an arbitrary float32
// query vector that need not correspond to any word in the embedding set.
func (s *Searcher) SearchVector(query []float32, k int) (Neighbors, error) {
	return s.Search(embedding.Embedding{
		Vector: query,
		Norm:   embutil.Norm(query),
	}, k)
}

// Search finds the top-K nearest neighbors to a query embedding using cosine
// similarity. Optionally, words listed in ignoreWord are excluded from results,
// which is useful for omitting the query word itself. The algorithm maintains a
// fixed-size ordered buffer: each candidate with a score above the current
// minimum bubbles up through the buffer, displacing lower-scoring entries.
func (s *Searcher) Search(query embedding.Embedding, k int, ignoreWord ...string) (Neighbors, error) {
	neighbors := make(Neighbors, k)

	// Map to quickly check if a word is to be ignored.
	ignoreWords := make(map[string]int, len(ignoreWord))
	for _, word := range ignoreWord {
		ignoreWords[word] = 0
	}

	// Keep track of lowest similarity score in the top-K buffer for early pruning.
	low := .0
	for _, item := range s.Items {
		// Drop iteration if the word is to be ignored.
		_, ok := ignoreWords[item.Word]
		if ok {
			continue
		}

		score := searchutil.Cosine(query.Vector, item.Vector, query.Norm, item.Norm)
		// Only consider candidates whose similarity exceeds the current cutoff.
		if score > low {
			temp := Neighbor{Word: item.Word, Similarity: score}
			// Bubble up the best match by swapping it past lower-scoring entries.
			for i := 0; i < len(neighbors); i++ {
				if temp.Similarity > neighbors[i].Similarity {
					temp, neighbors[i] = neighbors[i], temp
					neighbors[i].Rank = uint(i) + 1
				}
			}
			// The buffer is always sorted after the bubble; update the cutoff.
			low = neighbors[len(neighbors)-1].Similarity
		}
	}

	// Guard too few items in model: trim unused slots at the end.
	for i := 0; i < len(neighbors); i++ {
		if neighbors[i].Word == "" {
			k = i
		}
	}

	return neighbors[:k], nil
}
