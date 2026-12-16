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

// Package console provides an interactive read-eval-print loop for exploring
// word embeddings. Users can type a single word to find its nearest neighbors
// or enter arithmetic expressions such as "king - man + woman" to perform
// vector analogies. Input is parsed using Go's AST parser, so expressions must
// be valid Go identifiers combined with + or − operators.
package console

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"

	"github.com/e-gun/wego/pkg/embedding"
	"github.com/e-gun/wego/pkg/embedding/embutil"
	"github.com/e-gun/wego/pkg/search"
	"github.com/peterh/liner"
	"github.com/pkg/errors"
)

// searchparams holds the immutable parameters for console searches.
type searchparams struct {
	dim int
	k   int
}

// searchcursor accumulates intermediate results while evaluating a vector
// arithmetic expression: the two operand words and their combined vector.
type searchcursor struct {
	w1, w2 string
	vector []float32
}

// Console wraps a liner-based read-line state with a word-embedding Searcher
// to provide an interactive nearest-neighbor console.
type Console struct {
	*liner.State
	searcher *search.Searcher
	cursor   *searchcursor
	params   *searchparams
}

// New creates a new interactive Console backed by the given Searcher. The
// argument k specifies how many neighbors to return for each query.
func New(searcher *search.Searcher, k int) (*Console, error) {
	if searcher.Items.Empty() {
		return nil, errors.New("Number of items for searcher must be over 0")
	}
	return &Console{
		State:    liner.NewLiner(),
		searcher: searcher,
		cursor: &searchcursor{
			vector: make([]float32, searcher.Items[0].Dim),
		},
		params: &searchparams{
			dim: searcher.Items[0].Dim,
			k:   k,
		},
	}, nil
}

// Run starts the interactive prompt loop. It reads lines from stdin, evaluates
// them as either single-word lookups or vector arithmetic expressions, and
// prints the resulting nearest neighbors. The loop exits when the user types
// "exit".
func (c *Console) Run() error {
	defer c.Close()
	for {
		l, err := c.Prompt(">> ")
		if err != nil {
			fmt.Println("error: ", err)
		}
		switch l {
		case "exit":
			return nil
		case "":
			continue
		default:
			if err := c.eval(l); err != nil {
				fmt.Println(err)
			}
		}
	}
}

// eval dispatches the parsed Go expression to the appropriate search method.
// A plain identifier triggers a direct word lookup; a binary expression is
// evaluated as vector arithmetic, and the resulting vector is searched for
// nearest neighbors.
func (c *Console) eval(l string) error {
	defer func() {
		c.cursor.w1 = ""
		c.cursor.w2 = ""
		c.cursor.vector = make([]float32, c.params.dim)
	}()

	expr, err := parser.ParseExpr(l)
	if err != nil {
		return err
	}

	var neighbors search.Neighbors
	switch e := expr.(type) {
	case *ast.Ident:
		neighbors, err = c.searcher.SearchInternal(e.String(), c.params.k)
		if err != nil {
			fmt.Printf("failed to search with word=%s\n", e.String())
		}
	case *ast.BinaryExpr:
		if err := c.evalExpr(expr); err != nil {
			return err
		}
		neighbors, err = c.searcher.Search(embedding.Embedding{
			Vector: c.cursor.vector,
			Norm:   embutil.Norm(c.cursor.vector),
		}, c.params.k, c.cursor.w1, c.cursor.w2)
		if err != nil {
			fmt.Printf("failed to search with vector=%v\n", c.cursor.vector)
		}
	default:
		return errors.Errorf("invalid type %v", e)
	}
	neighbors.Describe()
	return nil
}

// evalExpr recursively validates that an expression consists only of
// identifiers and binary operations.
func (c *Console) evalExpr(expr ast.Expr) error {
	switch e := expr.(type) {
	case *ast.BinaryExpr:
		return c.evalBinaryExpr(e)
	case *ast.Ident:
		return nil
	default:
		return errors.Errorf("invalid type %v", e)
	}
}

// evalBinaryExpr resolves both operands to embeddings, looks them up in the
// searcher's index, and applies the operator as element-wise vector arithmetic.
func (c *Console) evalBinaryExpr(expr *ast.BinaryExpr) error {
	xi, err := c.evalAsEmbedding(expr.X)
	if err != nil {
		return err
	}
	yi, err := c.evalAsEmbedding(expr.Y)
	if err != nil {
		return nil
	}
	c.cursor.w1 = xi.Word
	c.cursor.w2 = yi.Word
	c.cursor.vector, err = arithmetic(xi.Vector, expr.Op, yi.Vector)
	return err
}

// evalAsEmbedding resolves an AST expression to a concrete Embedding by
// looking up the identifier string in the searcher's embedding index.
func (c *Console) evalAsEmbedding(expr ast.Expr) (embedding.Embedding, error) {
	if err := c.evalExpr(expr); err != nil {
		return embedding.Embedding{}, err
	}
	v, ok := expr.(*ast.Ident)
	if !ok {
		return embedding.Embedding{}, errors.Errorf("failed to parse %v", expr)
	}
	vi, ok := c.searcher.Items.Find(v.String())
	if !ok {
		return embedding.Embedding{}, errors.Errorf("not found word=%s in vector map", v.String())
	} else if err := vi.Validate(); err != nil {
		return embedding.Embedding{}, err
	}
	return vi, nil
}

// arithmetic applies an element-wise + or − operation to two vectors of equal length.
func arithmetic(v1 []float32, op token.Token, v2 []float32) ([]float32, error) {
	switch op {
	case token.ADD:
		return add(v1, v2)
	case token.SUB:
		return sub(v1, v2)
	default:
		return nil, errors.Errorf("invalid operator %v", op.String())
	}
}
