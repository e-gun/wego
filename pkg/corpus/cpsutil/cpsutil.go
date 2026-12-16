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

// Package cpsutil provides helpers for reading tokenized corpus files and
// building word-frequency filters used during model training. It supports
// plain single-word iteration as well as sliding-window co-occurrence pairs,
// both of which are consumed by embedding algorithms to build vocabularies
// and co-occurrence matrices.
package cpsutil

import (
	"bufio"
	"io"

	"github.com/e-gun/wego/pkg/corpus/dictionary"
)

func scanner(r io.Reader) *bufio.Scanner {
	s := bufio.NewScanner(r)
	s.Split(bufio.ScanWords)
	return s
}

// ReadWord seeks to the beginning of r and reads every whitespace-delimited
// token, passing each one to fn. Return early with an error from fn to abort
// scanning.
func ReadWord(r io.ReadSeeker, fn func(string) error) error {
	r.Seek(0, 0)
	scanner := scanner(r)
	for scanner.Scan() {
		if err := fn(scanner.Text()); err != nil {
			return err
		}
	}

	if err := scanner.Err(); err != nil && err != io.EOF {
		return err
	}

	return nil
}

// ReadWordWithForwardContext walks the corpus one token at a time using a
// sliding window of forward-looking context words. For each position, fn is
// called with (axis, context) pairs so that every word is paired with its
// next-n successors. This pattern drives co-occurrence statistics for models
// like GloVe. The trailing window after the last full iteration is flushed as
// well to include partial pairs at corpus boundaries.
func ReadWordWithForwardContext(r io.ReadSeeker, n int, fn func(string, string) error) error {
	r.Seek(0, 0)
	scanner := scanner(r)
	var (
		axis string
		ws   []string = make([]string, n)
	)
	postFn := func() error {
		for _, w := range ws {
			if err := fn(axis, w); err != nil {
				return err
			}
		}
		return nil
	}
	for {
		// On the first iteration (axis is empty) prime the axis and window.
		if axis == "" {
			if !scanner.Scan() {
				break
			}
			axis = scanner.Text()
			for i := 0; i < n; i++ {
				if !scanner.Scan() {
					break
				}
				ws[i] = scanner.Text()
			}
		} else {
			// Advance: the oldest window entry becomes the new axis.
			axis = ws[0]
			ws = ws[1:]
			if !scanner.Scan() {
				break
			}
			ws = append(ws, scanner.Text())
		}
		if err := postFn(); err != nil {
			return err
		}
	}
	// Flush any remaining axis-word pairs at the end of file.
	if err := postFn(); err != nil {
		return err
	}

	if err := scanner.Err(); err != nil && err != io.EOF {
		return err
	}

	return nil
}

// Filters is a collection of FilterFn predicates applied to dictionary IDs.
type Filters []FilterFn

// Any reports whether at least one filter in the collection matches the given
// dictionary ID, enabling short-circuit evaluation of multiple criteria.
func (f Filters) Any(id int, dic *dictionary.Dictionary) bool {
	var b bool
	for _, fn := range f {
		b = b || fn(id, dic)
	}
	return b
}

// FilterFn is a predicate that decides whether a dictionary ID should be
// filtered out based on its frequency or other properties.
type FilterFn func(int, *dictionary.Dictionary) bool

// MaxCount returns a filter that excludes IDs whose frequency exceeds v.
// Words that appear more than v times in the corpus are removed (e.g., common
// stop words). When v is 0 no words are excluded by this filter.
func MaxCount(v int) FilterFn {
	return FilterFn(func(id int, dic *dictionary.Dictionary) bool {
		return 0 < v && v < dic.IDFreq(id)
	})
}

// MinCount returns a filter that excludes IDs whose frequency is below v.
// Rare words with fewer than v occurrences are removed to reduce vocabulary
// noise. When v is 0 no words are excluded by this filter.
func MinCount(v int) FilterFn {
	return FilterFn(func(id int, dic *dictionary.Dictionary) bool {
		return 0 <= v && dic.IDFreq(id) < v
	})
}
