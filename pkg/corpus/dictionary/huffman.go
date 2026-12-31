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

import (
	"sort"

	"github.com/e-gun/wego/pkg/corpus/dictionary/node"
)

// HuffnamTree builds a Huffman tree over the dictionary vocabulary using word frequencies as node weights.
// The returned slice has one leaf node per vocabulary word (indexed by word ID).
// Each internal node gets an embedding vector of the given dimension, and each edge
// is labelled with Code 0 (left) or 1 (right), enabling hierarchical softmax during training.
// If dim is zero, leaf nodes have no associated vector (only internal nodes do).
func (d *Dictionary) HuffnamTree(dim int) []*node.Node {
	nodes := make([]*node.Node, d.maxid)
	set := make([]*node.Node, d.maxid)
	for i := 0; i < d.maxid; i++ {
		n := &node.Node{
			Val: d.IDFreq(i),
		}
		nodes[i] = n
		set[i] = n
	}

	sort.SliceStable(nodes, func(i, j int) bool {
		return nodes[i].Val < nodes[j].Val
	})
	for len(nodes) > 1 {
		left, right := nodes[0], nodes[1]
		merged := &node.Node{
			Val:    left.Val + right.Val,
			Vector: make([]float32, dim),
		}
		left.Code, right.Code = 0, 1
		left.Parent, right.Parent = merged, merged

		nodes = nodes[2:]
		idx := sort.Search(len(nodes), func(i int) bool {
			return nodes[i].Val >= merged.Val
		})

		nodes = append(nodes, &node.Node{})
		copy(nodes[idx+1:], nodes[idx:])
		nodes[idx] = merged
	}

	// Pre-build the root-to-node path for every leaf, single-threaded, before
	// concurrent access during training.
	for _, n := range set {
		n.BuildPath()
	}

	return set
}
