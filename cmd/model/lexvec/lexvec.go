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

// Package lexvec provides a cobra command for training LexVec models. LexVec
// applies matrix factorization using window sampling and negative sampling to
// produce improved word representations compared with standard Word2Vec.
package lexvec

import (
	"os"
	"path/filepath"
	"runtime/pprof"

	"github.com/pkg/errors"
	"github.com/spf13/cobra"

	"github.com/e-gun/wego/cmd/model/cmdutil"
	"github.com/e-gun/wego/pkg/model/lexvec"
	"github.com/e-gun/wego/pkg/model/modelutil/vector"
)

var (
	prof       bool
	inputFile  string
	outputFile string
	vectorType vector.Type
)

// New builds the "lexvec" sub-command wired up with training options and
// shared input/output/profiling flags.
func New() *cobra.Command {
	var opts lexvec.Options
	cmd := &cobra.Command{
		Use:   "lexvec",
		Short: "Lexvec: Matrix Factorization using Window Sampling and Negative Sampling for Improved Word Representations",
		RunE: func(cmd *cobra.Command, args []string) error {
			return execute(opts)
		},
	}

	cmdutil.AddInputFlags(cmd, &inputFile)
	cmdutil.AddOutputFlags(cmd, &outputFile)
	cmdutil.AddProfFlags(cmd, &prof)
	cmdutil.AddVectorTypeFlags(cmd, &vectorType)
	lexvec.LoadForCmd(cmd, &opts)
	return cmd
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// execute runs the LexVec training pipeline: opens the input corpus, constructs
// a model with the supplied options, trains it via matrix factorization over
// sampled contexts with negative sampling, and saves the resulting word vectors.
func execute(opts lexvec.Options) error {
	if prof {
		f, err := os.Create("cpu.prof")
		if err != nil {
			return err
		}
		pprof.StartCPUProfile(f)
		defer pprof.StopCPUProfile()
	}

	if fileExists(outputFile) {
		return errors.Errorf("%s is already existed", outputFile)
	} else if !fileExists(inputFile) {
		return errors.Errorf("Not such a file %s", inputFile)
	}
	if err := os.MkdirAll(filepath.Dir(outputFile), 0777); err != nil {
		return err
	}
	output, err := os.Create(outputFile)
	if err != nil {
		return err
	}
	input, err := os.Open(inputFile)
	if err != nil {
		return err
	}
	defer input.Close()
	mod, err := lexvec.NewForOptions(opts)
	if err != nil {
		return err
	}
	if err := mod.Train(input); err != nil {
		return err
	}
	return mod.Save(output, vectorType)
}
