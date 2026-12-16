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

// Package filter provides word-frequency filters used when building or querying a corpus.
// Filters can exclude words that appear too frequently (noise) or too rarely (sparse signals).
package filter

import (
	"github.com/spf13/cobra"

	"github.com/e-gun/wego/pkg/corpus/dictionary"
)

var (
	// defaultMaxCount is the default upper-frequency threshold; -1 means disabled.
	defaultMaxCount = -1

	// defaultMinCount is the default lower-frequency threshold.
	defaultMinCount = 5
)

// Options holds frequency-based filter thresholds for corpus words.
type Options struct {
	// MaxCount is the upper frequency limit. Words appearing more than this
	// many times are excluded (set to -1 to disable).
	MaxCount int

	// MinCount is the lower frequency limit. Words appearing fewer than this
	// many times are excluded.
	MinCount int
}

// DefaultOption returns an Options value with defaults: MaxCount disabled (-1),
// MinCount set to 5.
func DefaultOption() *Options {
	return &Options{
		MaxCount: defaultMaxCount,
		MinCount: defaultMinCount,
	}
}

// LoadForCmd populates opts from command-line flags bound to cmd.
func LoadForCmd(cmd *cobra.Command, opts *Options) {
	cmd.Flags().IntVar(&opts.MaxCount, "max-count", defaultMaxCount, "upper limit to filter words")
	cmd.Flags().IntVar(&opts.MinCount, "min-count", defaultMinCount, "lower limit to filter words")
}

// FilterFn is a predicate that decides whether a word (identified by its ID)
// should be filtered out of the corpus based on its frequency in the dictionary.
type FilterFn func(id int, dic *dictionary.Dictionary) bool

// MaxCount returns a filter function that excludes words whose frequency exceeds v.
// When v is non-positive, the filter always returns false (no exclusion).
func MaxCount(v int) FilterFn {
	return FilterFn(func(id int, dic *dictionary.Dictionary) bool {
		return 0 < v && v < dic.IDFreq(id)
	})
}

// MinCount returns a filter function that excludes words whose frequency is below v.
// When v is non-positive, the filter always returns false (no exclusion).
func MinCount(v int) FilterFn {
	return FilterFn(func(id int, dic *dictionary.Dictionary) bool {
		return 0 <= v && dic.IDFreq(id) < v
	})
}
