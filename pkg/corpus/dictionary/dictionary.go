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

// Package dictionary maps words to integer IDs and tracks their frequencies.
// It is the core vocabulary structure used by corpus implementations during text loading.
package dictionary

// inspired by
// - https://github.com/chewxy/lingo/blob/master/corpus/corpus.go
// - https://github.com/RaRe-Technologies/gensim/blob/3.8.1/gensim/corpora/dictionary.py

// Dictionary maps words to integer IDs and tracks each word's frequency of occurrence.
// IDs are assigned sequentially starting from 0 in the order that words first appear.
type Dictionary struct {
	// word2id maps each distinct word string to its unique integer ID.
	word2id map[string]int

	// id2word provides the inverse mapping from integer ID back to the original word.
	id2word []string

	// cfs holds the frequency count for each word, indexed by its ID.
	cfs []int

	// maxid is the next integer ID to assign; it also equals the number of unique words.
	maxid int
}

// New creates an empty Dictionary ready to accept words.
func New() *Dictionary {
	return &Dictionary{
		word2id: make(map[string]int),
		id2word: make([]string, 0),

		cfs: make([]int, 0),
	}
}

// Len returns the number of unique words in the dictionary.
func (d *Dictionary) Len() int {
	return d.maxid
}

// ID returns the integer ID for word and a boolean indicating whether it exists.
func (d *Dictionary) ID(word string) (int, bool) {
	id, ok := d.word2id[word]
	return id, ok
}

// WordFreq returns the number of times word has been seen in the corpus.
// It returns 0 if word is not in the dictionary.
func (d *Dictionary) WordFreq(word string) int {
	id, ok := d.word2id[word]
	if !ok {
		return 0
	}
	return d.cfs[id]
}

// Word returns the word string corresponding to id and a boolean indicating validity.
func (d *Dictionary) Word(id int) (string, bool) {
	if id >= d.maxid {
		return "", false
	}
	return d.id2word[id], true
}

// IDFreq returns the frequency of the word at id.
// It returns 0 if id is out of range.
func (d *Dictionary) IDFreq(id int) int {
	if id >= d.maxid {
		return 0
	}
	return d.cfs[id]
}

// Add registers one or more words in the dictionary, incrementing their frequency counts.
// Words that are not yet present receive a new integer ID.
func (d *Dictionary) Add(words ...string) {
	for _, word := range words {
		if id, ok := d.word2id[word]; ok {
			d.cfs[id]++
		} else {
			d.word2id[word] = d.maxid
			d.id2word = append(d.id2word, word)
			d.cfs = append(d.cfs, 1)
			d.maxid++
		}
	}
}
