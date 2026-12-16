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

// Package encode provides fast encoding and decoding of word-pair bigrams into
// a single uint64 key.  Each 32-bit half holds one word ID; pairs are normalised
// so that the smaller ID occupies the lower half, ensuring order-independent lookups.
package encode

// data structure for co-occurrence mapping:
// - https://blog.chewxy.com/2017/07/12/21-bits-english/

// EncodeBigram produces a deterministic uint64 key for an unordered pair of word IDs.
// The smaller ID is always stored in the lower 32 bits so that (a, b) and (b, a)
// produce the same key. Each word ID must fit in 32 bits (i.e., be less than 2^32).
func EncodeBigram(l1, l2 uint64) uint64 {
	if l1 < l2 {
		return encode(l1, l2)
	} else {
		return encode(l2, l1)
	}
}

// encode packs two 32-bit word IDs into a single uint64: the first argument
// occupies bits 0–31 and the second occupies bits 32–63.
func encode(l1, l2 uint64) uint64 {
	return l1 | (l2 << 32)
}

// DecodeBigram reverses EncodeBigram, returning the two constituent word IDs.
// The first return value is the smaller ID (originally stored in bits 0–31)
// and the second is the larger ID (originally stored in bits 32–63).
func DecodeBigram(pid uint64) (uint64, uint64) {
	f := pid >> 32
	return pid - (f << 32), f
}
