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

// Package vector provides utilities for saving word-vector matrices in a standard
// plain-text format (one line per word: "word v1 v2 ... vn"). It also defines
// Type constants that control whether aggregated or separate vectors are returned.
package vector

import (
	"bufio"
	"bytes"
	"fmt"
	"io"

	"github.com/e-gun/wego/pkg/corpus/dictionary"
	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
	"github.com/e-gun/wego/pkg/util/verbose"
	"github.com/pkg/errors"
)

// InvalidTypeError returns an error describing the invalid vector type and the
// accepted values (Single, Agg). It is used by models to validate caller input.
func InvalidTypeError(typ Type) error {
	return errors.Errorf("invalid vector type: %s not in %s|%s", typ, Single, Agg)
}

// Type indicates which word vectors a model should return when queried.
type Type = string

const (
	// Single returns only one of the parameter matrices per word.
	Single Type = "single"
	// Agg returns combined/merged vectors. The exact semantics depend on the model:
	// for Word2Vec with Negative Sampling it sums input + context vectors;
	// for GloVe and LexVec it typically returns only the input-side vectors.
	Agg Type = "agg"
)

// Save writes the dictionary words paired with their vectors from mat into f in
// a line-oriented plain-text format compatible with most NLP toolchains (e.g.,
// gensim, fastText). Each line has the form: "word dim1 dim2 ... dimN".
func Save(f io.Writer, dic *dictionary.Dictionary, mat *matrix.Matrix, verbose *verbose.Verbose, logBatch int) error {
	if dic.Len() != mat.Row() {
		return fmt.Errorf("different for length of dic and row of matrix: %d, %d", dic.Len(), mat.Row())
	}
	writer := bufio.NewWriter(f)
	defer writer.Flush()

	var buf bytes.Buffer
	// clk := clock.New()
	for i := 0; i < dic.Len(); i++ {
		word, _ := dic.Word(i)
		fmt.Fprintf(&buf, "%v ", word)
		for j := 0; j < mat.Col(); j++ {
			fmt.Fprintf(&buf, "%f ", mat.Slice(i)[j])
		}
		fmt.Fprintln(&buf)
		verbose.Do(func() {
			if i%logBatch == 0 {
				// fmt.Printf("saved %d words %v\r", i, clk.AllElapsed())
			}
		})
	}
	writer.WriteString(fmt.Sprintf("%v", buf.String()))
	verbose.Do(func() {
		// fmt.Printf("saved %d words %v\r\n", dic.Len(), clk.AllElapsed())
	})
	return nil
}
