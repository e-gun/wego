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

// Package model defines the common interfaces that all word-embedding models
// must implement. It provides a uniform API for training models on a corpus,
// saving trained vectors, and retrieving word-vector matrices.
package model

import (
	"context"
	"io"

	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
	"github.com/e-gun/wego/pkg/model/modelutil/vector"
)

// Model is the core interface for a word-embedding model.
// Implementations train on a corpus, save vectors in a standard format,
// and expose the resulting word-vector matrix. Reporter provides progress
// updates through channels (iteration count and status messages).
type Model interface {
	Train(io.ReadSeeker) error
	Save(io.Writer, vector.Type) error
	WordVector(vector.Type) *matrix.Matrix
	Reporter(chan int, chan string)
}

// ModelWithCtx extends Model with context support for cancellation.
// InsertContext sets a context that can be used to interrupt training early.
type ModelWithCtx interface {
	Train(io.ReadSeeker) error
	Save(io.Writer, vector.Type) error
	WordVector(vector.Type) *matrix.Matrix
	Reporter(chan int, chan string)
	InsertContext(ctx context.Context)
}
