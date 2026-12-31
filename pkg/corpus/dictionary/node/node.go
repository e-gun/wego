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

// Package node defines the tree node used by the dictionary's Huffman-tree
// construction for hierarchical softmax in word2vec. Each leaf corresponds to a
// vocabulary item, and each internal node carries an embedding vector updated
// during training along with the path from the root.
package node

// Node is a vertex in a Huffman tree used for hierarchical softmax during word2vec training.
// Leaf nodes represent vocabulary items (identified by Val), while internal nodes carry
// an embedding vector updated through gradient descent along the root-to-leaf path.
type Node struct {
	cache  []*Node // pre-computed path from root to this node; computed once at tree build time
	Parent *Node   // parent in the Huffman tree; nil for the root
	Val    int     // vocabulary index; only meaningful for leaf nodes

	Code   int       // bit code along the Huffman path (0 or 1)
	Vector []float32 // embedding vector for internal nodes, updated during training
}

// BuildPath fills n.cache with the path from root to this node. Must be called
// exactly once per node after the tree is fully built and before any concurrent access.
func (n *Node) BuildPath() {
	if n.cache != nil {
		return // already built
	}
	n.cache = make([]*Node, 0)
	for p := n; p != nil; p = p.Parent {
		n.cache = append(n.cache, p)
	}
	// Reverse in-place to get root-to-node order.
	for i, j := 0, len(n.cache)-1; i < j; i, j = i+1, j-1 {
		n.cache[i], n.cache[j] = n.cache[j], n.cache[i]
	}
}

// GetPath returns the slice of Nodes from the root to this node, up to at most
// `depth` levels. The path must have been pre-built via buildPath() before concurrent use.
// If depth exceeds the actual path length it is clamped to the available length.
func (n *Node) GetPath(depth int) []*Node {
	if len(n.cache) == 0 {
		return n.cache
	}
	if depth > len(n.cache) {
		depth = len(n.cache)
	}
	return n.cache[:depth]
}
