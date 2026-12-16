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

// Package embedding provides types and functions for working with word embeddings.
// An Embedding associates a word with a dense vector representation, typically produced
// by models like Word2Vec, GloVe, or LexVec. The Load function parses embeddings from
// the standard text format (one word per line followed by space-separated float values).
package embedding

import (
	"bufio"
	"io"
	"strconv"
	"strings"

	"github.com/pkg/errors"

	"github.com/e-gun/wego/pkg/embedding/embutil"
)

// Embedding represents a single word mapped to a dense vector in a continuous space.
// The Norm field stores the pre-computed L2 norm of the vector, used for efficient
// cosine similarity calculations during nearest-neighbor search.
type Embedding struct {
	Word   string
	Dim    int
	Vector []float32
	Norm   float64 // keep norm as float64 for precision in cosine similarity
}

// Validate checks that the embedding has a non-empty word and consistent dimension.
func (e Embedding) Validate() error {
	if e.Word == "" {
		return errors.New("Word is empty")
	} else if e.Dim == 0 || len(e.Vector) == 0 {
		return errors.Errorf("Dim of %s is zero", e.Word)
	} else if e.Dim != len(e.Vector) {
		return errors.Errorf("Dim and length of Vector must be same, Dim=%d, len(Vec)=%d", e.Dim, len(e.Vector))
	}
	return nil
}

// Embeddings is a collection of word embeddings that supports lookup and validation.
type Embeddings []Embedding

// Empty reports whether the collection contains no embeddings.
func (embs Embeddings) Empty() bool {
	return len(embs) == 0
}

// Find looks up an embedding by its word string. It performs a linear search
// through the collection and returns the embedding with true if found, or a zero
// value with false otherwise.
func (embs Embeddings) Find(word string) (Embedding, bool) {
	for _, emb := range embs {
		if word == emb.Word {
			return emb, true
		}
	}
	return Embedding{}, false
}

// Validate checks that all embeddings in the collection share the same dimension.
func (embs Embeddings) Validate() error {
	if len(embs) > 0 {
		dim := embs[0].Dim
		for _, emb := range embs {
			if dim != emb.Dim {
				return errors.Errorf("dimension for all vectors must be the same: %d but got %d", dim, emb.Dim)
			}
		}
	}
	return nil
}

// Load reads word embeddings from an io.Reader in the standard text format.
// Each non-blank line should contain a word token followed by space-separated
// floating-point vector components (e.g., as produced by GloVe or Word2Vec).
// Every embedding is validated during parsing; an error aborts loading.
func Load(r io.Reader) (Embeddings, error) {
	var embs Embeddings
	if err := parse(r, func(emb Embedding) error {
		if err := emb.Validate(); err != nil {
			return err
		}
		embs = append(embs, emb)
		return nil
	}); err != nil {
		return nil, err
	}
	return embs, nil
}

// parse scans the reader line by line, skipping blank lines, and calls the
// callback for each parsed embedding. Lines starting with a space are ignored
// (they can appear in some word-vector file formats).
func parse(r io.Reader, op func(Embedding) error) error {
	s := bufio.NewScanner(r)
	for s.Scan() {
		line := s.Text()
		if strings.HasPrefix(line, " ") {
			continue
		}
		emb, err := parseLine(line)
		if err != nil {
			return err
		}
		if err := op(emb); err != nil {
			return err
		}
	}
	if err := s.Err(); err != nil && err != io.EOF {
		return errors.Wrapf(err, "failed to scan")
	}
	return nil
}

// parseLine parses a single line of the standard word-vector text format.
// The first whitespace-delimited token is taken as the word; all subsequent
// tokens are parsed as float32 vector components. The L2 norm is computed
// and stored for later cosine-similarity lookups.
func parseLine(line string) (Embedding, error) {
	slice := strings.Fields(line)
	if len(slice) < 2 {
		return Embedding{}, errors.New("Must be over 2 lenghth for word and vector elems")
	}
	word := slice[0]
	vector := slice[1:]
	dim := len(vector)

	vec := make([]float32, dim)
	for k, elem := range vector {
		val, err := strconv.ParseFloat(elem, 32)
		if err != nil {
			return Embedding{}, err
		}
		vec[k] = float32(val)
	}
	return Embedding{
		Word:   word,
		Dim:    dim,
		Vector: vec,
		Norm:   embutil.Norm(vec),
	}, nil
}
