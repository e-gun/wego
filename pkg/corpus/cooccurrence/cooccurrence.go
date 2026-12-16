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

// Package co provides a co-occurrence counter for word bigrams appearing within
// a sliding window. Word pairs are encoded as uint64 keys so that counts can be
// stored efficiently in a hash map. Two counting modes are supported: simple
// increment per occurrence, and proximity-weighted (inverse distance) counting.
package co

import (
	"fmt"
	"math"

	"github.com/pkg/errors"

	"github.com/e-gun/wego/pkg/corpus/cooccurrence/encode"
)

// CountType determines how co-occurrence values are computed for each word pair.
type CountType = string

const (
	// Increment counts every bigram occurrence with a weight of 1.
	Increment CountType = "inc"

	// Proximity weights each bigram by the inverse of the distance between the two words.
	Proximity CountType = "prox"
)

func invalidCountTypeError(typ CountType) error {
	return fmt.Errorf("invalid relation type: %s not in %s|%s", typ, Increment, Proximity)
}

// Cooccurrence stores co-occurrence counts for word-pair bigrams.
type Cooccurrence struct {
	// typ determines the counting strategy (increment or proximity-weighted).
	typ CountType

	// ma maps an encoded bigram key to its accumulated count value.
	ma map[uint64]float64
}

// New creates a Cooccurrence with the given count type and no pre-allocated capacity.
func New(typ CountType) (*Cooccurrence, error) {
	return NewWithCapacity(typ, 0)
}

// NewWithCapacity creates a Cooccurrence map with a pre-allocated bucket array.
// The capacity hint lets Go skip intermediate resizes as pairs are added.
func NewWithCapacity(typ CountType, capacity int) (*Cooccurrence, error) {
	if typ != Increment && typ != Proximity {
		return nil, invalidCountTypeError(typ)
	}
	m := make(map[uint64]float64, capacity)
	return &Cooccurrence{typ: typ, ma: m}, nil
}

// EncodedMatrix returns the underlying map of encoded bigram keys to their counts.
func (c *Cooccurrence) EncodedMatrix() map[uint64]float64 {
	return c.ma
}

// MergeLocal merges entries from a pre-computed local map into c.ma.
// It is safe to call sequentially after goroutines have each produced their
// own independent local maps in parallel — the merge itself must be single-
// threaded (or protected by an external lock).
func (c *Cooccurrence) MergeLocal(local map[uint64]float64) {
	for k, v := range local {
		c.ma[k] += v
	}
}

// Add records a single bigram between left and right (word IDs) using the
// configured counting strategy.  Returns an error if proximity mode would
// divide by zero, or if the count type is unrecognised.
func (c *Cooccurrence) Add(left, right int) error {
	enc := encode.EncodeBigram(uint64(left), uint64(right))
	var val float64
	switch c.typ {
	case Increment:
		val = 1
	case Proximity:
		div := left - right
		if div == 0 {
			return errors.Errorf("Divide by zero on counting co-occurrence")
		}
		val = 1. / math.Abs(float64(div))
	default:
		return invalidCountTypeError(c.typ)
	}
	c.ma[enc] += val
	return nil
}
