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

// Package query provides a cobra command for finding the nearest neighbors of
// a given word in a pre-trained embedding file using cosine similarity.
package query

import (
	"os"

	"github.com/pkg/errors"
	"github.com/spf13/cobra"

	"github.com/e-gun/wego/cmd/query/cmdutil"
	"github.com/e-gun/wego/pkg/embedding"
	"github.com/e-gun/wego/pkg/search"
)

var (
	inputFile string
	rank      int
)

// New builds the "query" sub-command with flags for the embedding file and
// result count, and expects a single word argument to search for.
func New() *cobra.Command {
	cmd := &cobra.Command{
		Use:     "query",
		Short:   "Query similar words",
		Example: "  wego query -i example/word_vectors.txt microsoft",
		RunE: func(cmd *cobra.Command, args []string) error {
			return execute(args)
		},
	}
	cmdutil.AddInputFlags(cmd, &inputFile)
	cmdutil.AddRankFlags(cmd, &rank)
	return cmd
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// execute loads the embedding file, constructs a Searcher, runs an internal
// nearest-neighbor lookup for the supplied word argument, and prints the top-K
// results as a formatted table.
func execute(args []string) error {
	if !fileExists(inputFile) {
		return errors.Errorf("Not such a file %s", inputFile)
	} else if len(args) != 1 {
		return errors.Errorf("Input a single word %v", args)
	}
	input, err := os.Open(inputFile)
	if err != nil {
		return err
	}
	defer input.Close()
	embs, err := embedding.Load(input)
	if err != nil {
		return err
	}
	searcher, err := search.New(embs...)
	if err != nil {
		return err
	}
	neighbors, err := searcher.SearchInternal(args[0], rank)
	if err != nil {
		return err
	}
	neighbors.Describe()
	return nil
}
