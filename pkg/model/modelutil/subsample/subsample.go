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

// Package subsample implements word2vec-style frequency-based subsampling.
// During training, very frequent words (e.g., "the", "is") are randomly dropped
// with a probability that increases with their corpus frequency. This reduces
// computational overhead and improves the quality of embeddings for rarer words.
package subsample

import (
	"math"
	"math/rand"

	"github.com/e-gun/wego/pkg/corpus/dictionary"
)

// Subsampler decides whether to keep or discard a word during training based on
// its frequency. For each vocabulary index it stores a retention threshold z in [0,1).
type Subsampler struct {
	samples []float32
}

// New creates a subsampler for the given dictionary. The threshold controls how
// aggressively frequent words are down-sampled; typical values are 1e-3 to 1e-5.
// A word with frequency f(i) has discard probability:
//
//	z = 1 - sqrt(threshold / f(i))
func New(
	dic *dictionary.Dictionary,
	threshold float64,
) *Subsampler {
	samples := make([]float32, dic.Len())
	for i := 0; i < dic.Len(); i++ {
		z := 1. - math.Sqrt(threshold/float64(dic.IDFreq(i)))
		if z < 0 {
			z = 0
		}
		samples[i] = float32(z)
	}
	return &Subsampler{
		samples: samples,
	}
}

// Trial returns true if the word with index id should be kept (not subsampled out).
// It draws a uniform random number in [0,1) and keeps the word when rand < z.
func (s *Subsampler) Trial(id int) bool {
	bernoulliTrial := rand.Float64()
	var ok bool
	if float64(s.samples[id]) > bernoulliTrial {
		ok = true
	}
	return ok
}
