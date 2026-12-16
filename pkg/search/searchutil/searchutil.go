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

// Package searchutil provides low-level similarity computations used by the
// nearest-neighbor search routines. Pre-computed norms are accepted as arguments
// to avoid redundant L2 norm calculations when scoring many vector pairs.
package searchutil

// Cosine computes the cosine similarity between two float32 vectors given their
// pre-computed L2 norms n1 and n2. A zero norm returns 0 rather than producing
// a division-by-zero error. The result ranges from -1 (opposite) through 0
// (orthogonal) to +1 (identical direction).
func Cosine(v1, v2 []float32, n1, n2 float64) float64 {
	if n1 == 0 || n2 == 0 {
		return 0
	}
	var dot float64
	for i := range v1 {
		dot += float64(v1[i]) * float64(v2[i])
	}
	return dot / n1 / n2
}
