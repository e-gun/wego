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

// Package verbose provides a lightweight conditional-execution gate for
// verbose logging output. A Verbose instance runs its callback only when the
// verbose flag is enabled at construction time.
package verbose

// Verbose guards a block of code behind a boolean flag, enabling or disabling
// verbose diagnostic output without scattering if-statements throughout callers.
type Verbose struct {
	flag bool
}

// New creates a Verbose gate controlled by the supplied flag value. When flag
// is true, calls to Do execute their callbacks; otherwise they are no-ops.
func New(flag bool) *Verbose {
	return &Verbose{
		flag: flag,
	}
}

// Do runs fn only if verbose output is enabled for this instance.
func (v *Verbose) Do(fn func()) {
	if v.flag {
		fn()
	}
}
