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
	cache  []*Node // lazily-built, cached path from root to this node
	Parent *Node   // parent in the Huffman tree; nil for the root
	Val    int     // vocabulary index; only meaningful for leaf nodes

	Code   int       // bit code along the Huffman path (0 or 1)
	Vector []float32 // embedding vector for internal nodes, updated during training
}

// GetPath returns the slice of Nodes from the root to this node, up to at most
// `depth` levels. The path is built lazily on the first call and cached in the
// node for subsequent invocations. If depth exceeds the actual tree depth it is
// clamped to the number of available ancestors plus one.
func (n *Node) GetPath(depth int) []*Node {
	if n.cache == nil {
		re := func(nodes []*Node) {
			for i, j := 0, len(nodes)-1; i < j; i, j = i+1, j-1 {
				nodes[i], nodes[j] = nodes[j], nodes[i]
			}
		}
		n.cache = make([]*Node, 0)
		for p := n; p != nil; p = p.Parent {
			n.cache = append(n.cache, p)
		}
		re(n.cache)
	}
	if depth > len(n.cache) {
		depth = len(n.cache)
	}

	// hacky dodge for next; not sure what the consequences will be...
	// "panic: runtime error: slice bounds out of range [:1] with capacity 0"
	// but do note that the other panic at "pkg/model/word2vec/optimizer.go:115" is calling GetPath()

	if depth == 1 && len(n.cache) == 0 {
		n.cache = make([]*Node, 0)
		return n.cache
	}

	return n.cache[:depth]
}
